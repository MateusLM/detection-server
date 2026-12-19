"""The server: a Unix socket, each connection's requests answered in the order they came
(detection_server.protocol).

A connection's requests are read as they come, up to ``read_ahead`` beyond those being worked on,
and the frames of a detection scaled down as they arrive. Detections on the GPUs are worked on side
by side, one a GPU, each answered in its turn: a client that keeps several batches waiting for their
answers (``Loaded.at_once`` and one more) has every GPU at work, and the next batch made ready while
they are. On the CPU a connection's detections are worked on one at a time, the cores not split
between them; other connections each have a model of their own. Any other request waits for those
before it to be done, and those after it for it: a model freed, loaded or taught never runs beside a
detection asked before it.

Nothing is asked but what the protocol says; anything else is answered as a bad request. The
socket is the user's alone (0600), in the user's runtime folder unless told otherwise.
"""

from __future__ import annotations

import os
import queue
import socket
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from pydantic import ValidationError

from detection_server import machine
from detection_server.classifier import Classifiers
from detection_server.models import Gpus, Models
from detection_server.predictor import Predictor
from detection_server.protocol import (
    REQUEST,
    Answer,
    BoxType,
    Classify,
    Detect,
    Detected,
    Done,
    Failing,
    Failure,
    Fit,
    Fitted,
    Interpolation,
    Load,
    On,
    Op,
    ProtocolError,
    Request,
    Shape,
    StatusAsked,
    Teach,
    Unload,
    box_parts,
    pictures_in,
    receive,
    send,
)

#: What a request is answered with: its answer, and the payload that goes with it.
Answering = tuple[Answer | Failure, Sequence[np.ndarray]]


class Turn(StrEnum):
    """How a request is worked on beside a connection's others."""

    #: Beside those before and after it: a detection on the GPUs, a GPU each.
    SIDE_BY_SIDE = auto()
    #: After the connection's others of its kind, while the next are read: a detection on the CPU,
    #: the cores not split between them.
    IN_ORDER = auto()
    #: Alone: after every one before it, and before any after it is read.
    ALONE = auto()


@dataclass(frozen=True)
class Settings:
    """How the server works: on which GPUs, how many models each may hold, how far ahead a
    connection is read, and how many threads scale frames down."""

    #: The GPUs to work on, by CUDA's number; every one it sees when None.
    gpus: tuple[int, ...] | None = None
    models_per_gpu: int = 1
    #: Requests read beyond those being worked on: one is enough for the next batch to be made
    #: ready while the GPUs work; more only hold more frames in memory.
    read_ahead: int = 1
    preparing_threads: int = min(8, os.cpu_count() or 2)


@dataclass
class Received:
    """A message read off a connection: its request (or why it is none), its payload, and a
    detection's frames, being scaled down already where its model was loaded."""

    request: Request | None
    payload: bytearray
    refused: Failure | None = None
    frames: list[np.ndarray] | None = None
    prepared: list[Future[np.ndarray | None]] | None = None
    turn: Turn = Turn.ALONE


class Server:
    """What the server does, with the weights in *folder*: each request answered."""

    def __init__(self, folder: Path, settings: Settings | None = None, gpus: Gpus | None = None) -> None:
        settings = settings if settings is not None else Settings()
        self.folder = folder
        self.settings = settings
        self.gpus = gpus if gpus is not None else Gpus.visible(settings.gpus)
        self.models = Models(folder, self.gpus, settings.models_per_gpu)
        self.classifiers = Classifiers(folder, self.gpus)
        self._preparing = ThreadPoolExecutor(settings.preparing_threads, thread_name_prefix="preparing")
        #: Where requests are worked on: as many at once as there are devices, and as many more
        #: as the connections read ahead.
        self._working = ThreadPoolExecutor(thread_name_prefix="working")
        self._handlers: dict[Op, Callable[[Any, Received], Answering]] = {
            Op.STATUS: self._status,
            Op.LOAD: self._load,
            Op.FIT: self._fit,
            Op.DETECT: self._detect,
            Op.UNLOAD: self._unload,
            Op.CLASSIFY: self._classify,
            Op.TEACH: self._teach,
        }

    def received(self, header: bytes, payload: bytearray) -> Received:
        """The message of *header* and *payload*, a detection's frames set to be scaled down now."""
        try:
            request = REQUEST.validate_json(header)
        except ValidationError as exc:
            return Received(None, payload, Failure(kind=Failing.BAD_REQUEST, error=str(exc)))
        if not isinstance(request, Detect):
            return Received(request, payload)
        try:
            frames = pictures_in(request.frames, payload)
        except ProtocolError as exc:
            return Received(request, payload, Failure(kind=Failing.BAD_REQUEST, error=str(exc)))
        found = self.models.loaded_now(request.model)
        one_size = len({frame.shape for frame in frames}) == 1
        prepared = [self._preparing.submit(found.predictor.prepare, frame) for frame in frames] \
            if found is not None and one_size else None
        turn = Turn.SIDE_BY_SIDE if self.models.resolved(request.model).on is On.GPU else Turn.IN_ORDER
        return Received(request, payload, frames=frames, prepared=prepared, turn=turn)

    def work_on(self, received: Received, in_order: ThreadPoolExecutor | None = None) -> Future[Answering]:
        """The request *received* being answered, on a thread of the server's, or *in_order* after
        the others there."""
        return (in_order or self._working).submit(self.answer, received)

    def answer(self, received: Received) -> Answering:
        """The request *received* done, or why it could not be."""
        request = received.request
        if request is None or received.refused is not None:
            assert received.refused is not None
            return received.refused, ()
        try:
            return self._handlers[request.op](request, received)
        except ProtocolError as exc:
            return Failure(kind=Failing.BAD_REQUEST, error=str(exc)), ()
        except Exception as exc:  # noqa: BLE001 - said to the one who asked
            out_of_memory = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
            logger.opt(exception=not out_of_memory).warning("{} failed: {}", request.op, exc)
            for gpu in self.gpus.all:
                gpu.free()
            return Failure(kind=Failing.OUT_OF_MEMORY if out_of_memory else Failing.FAILED,
                           error=f"{type(exc).__name__}: {exc}"), ()

    def _status(self, _: StatusAsked, __: Received) -> Answering:
        return machine.status(self.folder, self.gpus), ()

    def _load(self, request: Load, _: Received) -> Answering:
        return self.models.loaded(request.model), ()

    def _fit(self, request: Fit, _: Received) -> Answering:
        with self.models.using(request.model) as found:
            return Fitted(size=found.predictor.fitted(request.shape), interpolation=Interpolation.LINEAR), ()

    def _detect(self, request: Detect, received: Received) -> Answering:
        frames = received.frames if received.frames is not None else pictures_in(request.frames, received.payload)
        if not frames:
            return Detected(rows=(), boxes=BoxType.FLOAT32), ()
        with self.models.using(request.model) as found:
            outputs = self._infer(found.predictor, frames, received.prepared, request.scaled_from)
        rows, kind, parts = box_parts([output.numpy() for output in outputs])
        return Detected(rows=rows, boxes=kind), parts

    def _infer(self, predictor: Predictor, frames: list[np.ndarray],
               prepared: list[Future[np.ndarray | None]] | None,
               scaled_from: Sequence[Shape] | None) -> list[torch.Tensor]:
        """*frames*' detections, in the pixels of the frames they are (or were *scaled_from*).

        Each frame is scaled down and padded ahead on the preparing threads when they are all one
        size (as Ultralytics, given frames of several sizes, would have scaled them otherwise): the
        model sees the same either way, and the boxes go back to the frames' pixels by Ultralytics'
        own step. Frames the client scaled down are only padded: they must be what the model
        scales the frames they came from down to (:meth:`Predictor.fitted`), all of one size.
        *prepared*: the frames being made ready already, as they arrived; else they are now."""
        shapes = {(int(frame.shape[0]), int(frame.shape[1])) for frame in frames}
        if scaled_from is not None:
            self._check_scaled(predictor, shapes, scaled_from, len(frames))
        if len(shapes) == 1:
            made = [future.result() for future in prepared] if prepared is not None \
                else list(self._preparing.map(predictor.prepare, frames))
            ready = [frame for frame in made if frame is not None]
            if len(ready) == len(frames):
                return predictor.inference(ready, list(scaled_from) if scaled_from else [shapes.pop()] * len(frames))
        if scaled_from is not None:
            raise RuntimeError("The model has not run yet, and cannot take frames scaled down already.")
        return predictor.inference(frames)

    @staticmethod
    def _check_scaled(predictor: Predictor, shapes: set[Shape], scaled_from: Sequence[Shape], frames: int) -> None:
        """Frames scaled down as the model would have, all of one size from one size, or refused."""
        sources = set(scaled_from)
        if len(scaled_from) != frames or len(sources) != 1 or len(shapes) != 1:
            raise ProtocolError("Frames scaled down go all of one size, scaled from one size, each said.")
        source, shape = sources.pop(), next(iter(shapes))
        fitted = predictor.fitted(source)
        if fitted != shape:
            raise ProtocolError(f"Frames scaled from {source} are {shape}, not the {fitted} the model scales them to.")

    def _unload(self, request: Unload, _: Received) -> Answering:
        self.models.unload(request.on)
        self.classifiers.unload(request.on)
        return Done(), ()

    def _classify(self, request: Classify, received: Received) -> Answering:
        return self.classifiers.classify(request, pictures_in(request.pictures, received.payload)), ()

    def _teach(self, request: Teach, _: Received) -> Answering:
        return self.classifiers.teach(request), ()


def serve(server: Server, path: Path) -> None:
    """Answer whoever connects to *path*, until the process is stopped."""
    listener = _listening(path)
    logger.info("Listening on {}, on {}", path, ", ".join(server.gpus.names) or "the CPU")
    try:
        while True:
            connection, _ = listener.accept()
            threading.Thread(target=_converse, args=(server, connection), daemon=True,
                             name="connection").start()
    finally:
        listener.close()
        path.unlink(missing_ok=True)


def _listening(path: Path) -> socket.socket:
    """A socket listening at *path*, the user's alone; refused while another server answers there."""
    if path.exists():
        probe = socket.socket(socket.AF_UNIX)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()  # left by a server that stopped
        else:
            raise SystemExit(f"Another server is answering on {path}.")
        finally:
            probe.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    listener = socket.socket(socket.AF_UNIX)
    old_mask = os.umask(0o177)
    try:
        listener.bind(str(path))
    finally:
        os.umask(old_mask)
    listener.listen(16)
    return listener


def _converse(server: Server, connection: socket.socket) -> None:
    """Read *connection*'s requests as they come and set them to be worked on as their turn says
    (:class:`Turn`); their answers sent in order by a thread of their own, until it closes."""
    answers: queue.Queue[Future[Answering] | None] = queue.Queue(
        maxsize=server.models.at_once + server.settings.read_ahead)
    sending = threading.Thread(target=_send_in_order, args=(connection, answers), daemon=True, name="sending")
    sending.start()
    in_order = ThreadPoolExecutor(1, thread_name_prefix="in-order")
    working: deque[Future[Answering]] = deque()
    with connection:
        try:
            while (message := receive(connection)) is not None:
                received = server.received(*message)
                alone = received.turn is Turn.ALONE
                if alone:
                    wait(working)  # after every one before it
                    working.clear()
                answer = server.work_on(received, in_order if received.turn is Turn.IN_ORDER else None)
                if alone:
                    wait([answer])  # and before any after it
                working.append(answer)
                while working and working[0].done():
                    working.popleft()
                answers.put(answer)
        except (ConnectionError, OSError) as exc:
            logger.debug("A connection ended: {}", exc)
        finally:
            answers.put(None)
            sending.join()
            in_order.shutdown(wait=False)


def _send_in_order(connection: socket.socket, answers: queue.Queue[Future[Answering] | None]) -> None:
    """Send each answer as it is done, in the order its request came; once the connection is
    gone, only take them, for the reading to end."""
    gone = False
    for answering in iter(answers.get, None):
        answer, parts = answering.result()
        if gone:
            continue
        try:
            send(connection, answer, parts)
        except OSError as exc:
            logger.debug("A connection ended before its answer: {}", exc)
            gone = True
