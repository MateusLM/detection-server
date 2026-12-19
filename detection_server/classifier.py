"""Image classifiers: taught from pictures sorted into classes, and asked about others.

On a GPU when asked for one and there is one free (detection_server.models.Gpus), else on the CPU.
"""

from __future__ import annotations

import shutil
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from ultralytics import YOLO

from detection_server.models import Gpu, Gpus
from detection_server.protocol import Classified, Classify, On, Taught, Teach

#: The name Ultralytics gives the CPU; a GPU's is its CUDA number.
CPU = "cpu"


class Classifiers:
    """The classifiers asked about, kept loaded by their weights' file and the device they run on;
    taught from the weights in *folder*."""

    def __init__(self, folder: Path, gpus: Gpus) -> None:
        self.folder = folder
        self.gpus = gpus
        self._loaded: dict[tuple[str, int, str], tuple[YOLO, threading.Lock]] = {}
        self._lock = threading.Lock()

    def classify(self, request: Classify, pictures: Sequence[np.ndarray]) -> Classified:
        """How sure the classifier in ``request.weights`` is of each class, for each picture."""
        if request.on is On.GPU and self.gpus.all:
            with self.gpus.one() as gpu:
                return self._classified(request, pictures, _device(gpu))
        return self._classified(request, pictures, CPU)

    def teach(self, request: Teach) -> Taught:
        """A classifier taught from ``request.base`` on ``request.data``, its best weights kept
        at ``request.out``."""
        if request.on is On.GPU and self.gpus.all:
            with self.gpus.one() as gpu:
                taught = self._taught(request, _device(gpu))
                gpu.free()
                return taught
        return self._taught(request, CPU)

    def unload(self, on: On | None) -> None:
        """Let go of the classifiers *on* a device, any when None."""
        with self._lock:
            for key in [key for key in self._loaded if on is None or (key[2] == CPU) == (on is On.CPU)]:
                del self._loaded[key]
        if on in (None, On.GPU):
            for gpu in self.gpus.all:
                gpu.free()

    def _classified(self, request: Classify, pictures: Sequence[np.ndarray], device: str) -> Classified:
        model, lock = self._model(Path(request.weights), device)
        if not pictures:
            return Classified(names=_names(model), probs=())
        with lock:
            results: Any = model.predict(list(pictures), imgsz=request.img_size, device=device, verbose=False)
        return Classified(names=_names(model),
                          probs=tuple(tuple(float(p) for p in r.probs.data.tolist()) for r in results))

    def _taught(self, request: Teach, device: str) -> Taught:
        base = self.folder / Path(request.base).name
        model = YOLO(str(base)) if base.exists() else _fetched(request.base, base)
        # No mixed precision, whose check would fetch another model first.
        model.train(data=request.data, epochs=request.epochs, imgsz=request.img_size, batch=request.batch,
                    device=device, workers=request.workers, amp=False, project=request.work, name="run",
                    exist_ok=True, plots=False, verbose=False)
        assert model.trainer is not None
        Path(request.out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model.trainer.best, request.out)
        return Taught(weights=request.out)

    def _model(self, weights: Path, device: str) -> tuple[YOLO, threading.Lock]:
        """The classifier in *weights* as it is now on disk, loaded once on *device*."""
        key = (str(weights), weights.stat().st_mtime_ns, device)
        with self._lock:
            found = self._loaded.get(key)
            if found is None:
                for old in [old for old in self._loaded if old[0] == key[0] and old[2] == device]:
                    del self._loaded[old]  # taught again since
                found = self._loaded[key] = (YOLO(str(weights), task="classify"), threading.Lock())
        return found


def _device(gpu: Gpu) -> str:
    """*gpu* as Ultralytics names it."""
    return str(gpu.index)


def _names(model: YOLO) -> dict[int, str]:
    return {int(index): str(name) for index, name in model.names.items()}


def _fetched(name: str, path: Path) -> YOLO:
    """Have Ultralytics fetch *name*, and keep it at *path*."""
    logger.info("{} is not in {}: downloading it", name, path.parent)
    model = YOLO(name)
    if Path(name).exists():
        shutil.move(name, path)
    return model
