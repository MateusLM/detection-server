"""The detection models the server holds, by how each is run (:class:`Model`), on its GPUs and CPU.

Each GPU (:class:`Gpus`) does one thing at a time, whoever asks: a detection, a model loaded or
freed, a classifier taught. A model asked for runs on a GPU holding it already when one is free,
else on any free one, which loads it, freeing the one it used least lately when it holds as many
as it may (``models_per_gpu``). A request can name its GPU (``Model.gpu``): different cards can
disagree in a box's last digits, identical ones never. The CPU holds as many models as are used
at once: a request on the CPU borrows one of its own, a model not being safe to run from two
threads, and gives it back for the next.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import os.path as osp
import shutil
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from ultralytics import YOLO

from detection_server.predictor import Predictor
from detection_server.protocol import Backend, Loaded, Model, On


@dataclass(frozen=True)
class LoadedModel:
    predictor: Predictor
    #: What loading it settled, as the protocol says it.
    loaded: Loaded


@dataclass
class Gpu:
    """One GPU: its CUDA index, the models it holds (the one used least lately first), and whether
    it is at work."""

    index: int
    held: OrderedDict[Model, LoadedModel] = field(default_factory=OrderedDict)
    busy: bool = False

    @property
    def device(self) -> str:
        return f"cuda:{self.index}"

    def free(self) -> None:
        """Hand PyTorch's cached blocks on it back, after a model is let go or a batch failed."""
        gc.collect()
        with torch.cuda.device(self.index):
            torch.cuda.empty_cache()


class Gpus:
    """The GPUs the server works on: those of *indices* (CUDA's numbering), each given out to one
    caller at a time."""

    def __init__(self, indices: Sequence[int]) -> None:
        self.all = [Gpu(index) for index in indices]
        self._turn = threading.Condition()

    @classmethod
    def visible(cls, only: Sequence[int] | None = None) -> Gpus:
        """Every GPU CUDA sees, or those of them in *only*."""
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return cls([i for i in range(count) if only is None or i in only])

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(torch.cuda.get_device_name(gpu.index) for gpu in self.all)

    @contextmanager
    def one(self, holding: Model | None = None, index: int | None = None) -> Iterator[Gpu]:
        """A GPU for the caller alone while it is held, waited for: the one numbered *index* when
        asked for, else a free one, one *holding* the model first."""
        if not self.all:
            raise RuntimeError("There is no GPU to work on.")
        if index is not None and all(gpu.index != index for gpu in self.all):
            raise ValueError(f"There is no GPU {index} here: {[gpu.index for gpu in self.all]}.")
        with self._turn:
            while (gpu := self._free(holding, index)) is None:
                self._turn.wait()
            gpu.busy = True
        try:
            yield gpu
        finally:
            with self._turn:
                gpu.busy = False
                self._turn.notify_all()

    def holding(self, model: Model) -> LoadedModel | None:
        """*model* where a GPU holds it, at work or not, for its frames to be scaled down ahead."""
        for gpu in self.all:
            found = gpu.held.get(model)
            if found is not None:
                return found
        return None

    def _free(self, holding: Model | None, index: int | None) -> Gpu | None:
        free = [gpu for gpu in self.all if not gpu.busy and (index is None or gpu.index == index)]
        return next((gpu for gpu in free if holding in gpu.held), free[0] if free else None)


class Models:
    """The detection models loaded from the weights in *folder*: on *gpus*, at most
    *models_per_gpu* on each, and on the CPU."""

    def __init__(self, folder: Path, gpus: Gpus, models_per_gpu: int = 1) -> None:
        self.folder = folder
        self.gpus = gpus
        self.models_per_gpu = max(1, models_per_gpu)
        #: The models on the CPU no request is using, by the settings each was asked for with.
        self._idle: dict[Model, list[LoadedModel]] = {}
        self._idle_lock = threading.Lock()

    @property
    def at_once(self) -> int:
        """How many detections it works on at the same time: one a GPU, or one on the CPU."""
        return max(1, len(self.gpus.all))

    def loaded(self, model: Model) -> Loaded:
        """*model* loaded, on every GPU it may run on (its own if it names one), and what loading
        it settled, with how many of its detections are worked on at once."""
        settled = self.resolved(model)
        if settled.on is not On.GPU:
            with self.using(model) as found:
                return found.loaded
        indices = [model.gpu] if model.gpu is not None else [gpu.index for gpu in self.gpus.all]
        first: LoadedModel | None = None
        for index in indices:
            with self.gpus.one(model, index) as gpu:
                found = self._on(gpu, model, settled)
                first = first or found
        assert first is not None
        return first.loaded.model_copy(update={"at_once": len(indices)})

    @contextmanager
    def using(self, model: Model) -> Iterator[LoadedModel]:
        """*model*, loaded, for the caller alone while it is held."""
        settled = self.resolved(model)
        if settled.on is On.GPU:
            with self.gpus.one(model, model.gpu) as gpu:
                yield self._on(gpu, model, settled)
            return
        with self._idle_lock:
            idle = self._idle.setdefault(model, [])
            found = idle.pop() if idle else None
        if found is None:
            found = load(settled, self.folder)
        try:
            yield found
        finally:
            with self._idle_lock:
                self._idle.setdefault(model, []).append(found)

    def loaded_now(self, model: Model) -> LoadedModel | None:
        """*model*, where it is loaded already, for its frames to be scaled down ahead of its turn
        (Predictor.prepare reads the model, never changes it); None where it is not."""
        if self.resolved(model).on is On.GPU:
            return self.gpus.holding(model)
        with self._idle_lock:
            idle = self._idle.get(model)
            return idle[-1] if idle else None

    def unload(self, on: On | None) -> None:
        """Let go of the models *on* a device, any when None: each GPU's as it is free."""
        if on in (None, On.GPU):
            for each in self.gpus.all:
                with self.gpus.one(index=each.index) as gpu:
                    if gpu.held:
                        logger.info("Letting go of {} on {}", ", ".join(m.weights for m in gpu.held), gpu.device)
                        gpu.held.clear()
                        gpu.free()
        if on in (None, On.CPU):
            with self._idle_lock:
                self._idle.clear()

    def resolved(self, model: Model) -> Model:
        """*model* as it can be run here: on the CPU when there is no GPU, and TensorRT and half
        precision, CUDA's alone, only on a GPU."""
        on = model.on if model.on is On.CPU or self.gpus.all else On.CPU
        if on is not model.on:
            logger.warning("No GPU to run {} on: on the CPU", model.weights)
        if on is On.CPU:
            return model.model_copy(update={"on": on, "fp16": False, "tensorrt": False, "gpu": None})
        if model.tensorrt and not tensorrt_installed():
            # Ultralytics, asked to export without it, installs it: never behind the server's back.
            logger.warning("TensorRT is not installed: {} runs through PyTorch", model.weights)
            return model.model_copy(update={"tensorrt": False})
        return model

    def _on(self, gpu: Gpu, model: Model, settled: Model) -> LoadedModel:
        """*model* on *gpu*, loaded there if it is not, the one it used least lately let go of
        first when it holds as many as it may."""
        found = gpu.held.get(model)
        if found is None:
            while len(gpu.held) >= self.models_per_gpu:
                old, _ = gpu.held.popitem(last=False)
                logger.info("Letting go of {} on {}", old.weights, gpu.device)
                gpu.free()
            found = gpu.held[model] = load(settled, self.folder, gpu)
        gpu.held.move_to_end(model)
        return found


def tensorrt_installed() -> bool:
    """Whether TensorRT engines can be built: looked for, not imported, which is slow and can fail noisily."""
    return importlib.util.find_spec("tensorrt") is not None


def load(model: Model, folder: Path, gpu: Gpu | None = None) -> LoadedModel:
    """*model* loaded from *folder*, as :meth:`Models.resolved` settled it, on *gpu* (the CPU when
    None), and warmed up."""
    folder.mkdir(parents=True, exist_ok=True)
    name = osp.basename(model.weights)
    path = str(folder / name)
    device = gpu.device if gpu is not None else "cpu"
    logger.info("Loading {} on {}, at {} px{}{}", name, device, model.img_size,
                ", half precision" if model.fp16 else "", ", TensorRT" if model.tensorrt else "")
    if model.tensorrt and gpu is not None:
        yolo = _tensorrt_engine(path, name, folder, gpu.index, fp16=model.fp16, img_size=model.img_size,
                                batch_size=model.batch_size)
        # An engine cannot be moved: it is told its GPU each time it runs.
        predictor = Predictor(yolo, model, device=gpu.device)
    else:
        yolo = YOLO(path) if osp.exists(path) else _download(name, path, folder)
        # Ultralytics runs a model on the device it was moved to.
        yolo.to(device)
        predictor = Predictor(yolo, model)
    strides = getattr(yolo.model, "stride", None)  # none on a TensorRT engine
    loaded = Loaded(
        names={int(index): str(label) for index, label in yolo.names.items()},
        stride=int(strides.max()) if strides is not None else 32,
        task=str(yolo.task), backend=Backend.TENSORRT if model.tensorrt else Backend.PYTORCH,
        on=model.on, gpu=gpu.index if gpu is not None else None, fp16=model.fp16, tensorrt=model.tensorrt,
        at_once=1)
    _warm_up(predictor, model.img_size, gpu)
    logger.info("Loaded {} on {}: {} with {} classes, stride {}", name, device, loaded.task, len(loaded.names),
                loaded.stride)
    return LoadedModel(predictor, loaded)


def _warm_up(predictor: Predictor, img_size: int, gpu: Gpu | None) -> None:
    """A dummy inference, to initialise CUDA's kernels or TensorRT before the first frame,
    and to have Ultralytics make the predictor that scales frames down (Predictor.prepare)."""
    try:
        predictor.inference([np.zeros((img_size, img_size, 3), dtype=np.uint8)])
    except Exception as exc:  # noqa: BLE001 - the first real frames say what is wrong
        logger.warning("Warming up failed: {}", exc)
    if gpu is not None:
        torch.cuda.synchronize(gpu.index)


def _download(name: str, path: str, folder: Path) -> YOLO:
    """Have Ultralytics fetch *name*, and keep the file at *path*."""
    logger.info("{} is not in {}: downloading it", name, folder)
    model = YOLO(name)
    if osp.exists(name):
        shutil.move(name, path)
        logger.info("Kept at {}", path)
    return model


def _move_first_found(candidates: list[str], target: str, label: str) -> None:
    """Move the first of *candidates* that exists to *target*, unless *target* already does."""
    source = next((candidate for candidate in candidates if osp.exists(candidate)), None)
    if source and not osp.exists(target):
        shutil.move(source, target)
        logger.info("Moved {} to {}", label, target)


def _tensorrt_engine(path: str, name: str, folder: Path, index: int, *, fp16: bool, img_size: int,
                     batch_size: int) -> YOLO:
    """The TensorRT engine for this model, size and batch, on GPU *index*, exported first if needed."""
    # An engine is built for one input size, so a size other than the usual 640
    # gets an engine of its own rather than a 640 one that cannot take the frame.
    size_tag = "" if img_size == 640 else f"_{img_size}"
    suffix = f"_b{batch_size}{size_tag}" if batch_size > 1 else size_tag
    engine_name = path.replace(".pt", f"{suffix}.engine")
    onnx_name = path.replace(".pt", f"{suffix}.onnx")

    if osp.exists(engine_name):
        logger.info("Loading the TensorRT engine {}", engine_name)
        try:
            model = YOLO(engine_name)
            _ = model.names  # a broken engine has none
            return model
        except Exception as exc:  # noqa: BLE001 - exported again
            logger.error("The TensorRT engine failed to load ({}): exporting it again", exc)
            os.remove(engine_name)

    logger.info("Exporting the model to a TensorRT engine: several minutes the first time")
    if not osp.exists(path):
        _download(name, path, folder)
    exported_path = YOLO(path).export(
        format="engine", imgsz=img_size, half=fp16, simplify=True, nms=True, device=index, batch=batch_size,
        dynamic=True)

    # The engine may land at the full exported path (models/yolo12x.engine) or as just
    # its name in the working folder: both are looked in.
    exported = str(exported_path)
    _move_first_found([exported, osp.basename(exported)], engine_name, "the TensorRT engine")
    _move_first_found([path.replace(".pt", ".onnx"), name.replace(".pt", ".onnx")], onnx_name, "the ONNX model")
    logger.info("TensorRT export done: {}", engine_name)
    return YOLO(engine_name)
