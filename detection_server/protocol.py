# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The detection-server authors
"""What a client and the detection server say to each other, over a Unix socket.

Under the MIT licence, unlike the rest of the server, so that a client of any licence can hold
a copy of it: it knows nothing of either side, only what can be asked, what is answered, and
how each goes over the socket. Raise :data:`PROTOCOL` whenever it changes: a client asks the
server's first (:class:`Status`) and refuses one that differs.

A message is two lengths (:data:`LENGTHS`: its header's, 4 bytes, and its payload's, 8 bytes,
both big-endian), its header (UTF-8 JSON, one of the models below) and its payload: the
pictures a request is about, or the boxes found in them. A picture goes as its rows of BGR
bytes, said by its height and width (:data:`Shape`); a frame's boxes as rows of six numbers,
``x1, y1, x2, y2, score, class``, in the picture's pixels, little-endian, of the type the
answer says (:class:`BoxType`).

A client may send its frames scaled down as the model would scale them (:class:`Fit`), and the
sizes they were scaled from (``Detect.scaled_from``): far fewer bytes, and the boxes the same to
the last bit where it scales them with the OpenCV the server has (``Versions.opencv``).

Every request is answered once, in order: by what it asked for, or by a :class:`Failure`.
"""

from __future__ import annotations

import functools
import os
import socket
import struct
from collections.abc import Sequence
from enum import StrEnum, auto
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

#: Raised whenever what is asked or answered changes.
PROTOCOL = 1

#: The two lengths a message starts with: its header's and its payload's.
LENGTHS = struct.Struct(">IQ")
#: The longest header either side reads: a header is a few lines of JSON.
MOST_HEADER = 1 << 20
#: The longest payload either side reads: a batch of 4K frames is under a gigabyte.
MOST_PAYLOAD = 4 << 30

#: Where the socket is, when ``DETECTION_SERVER_SOCKET`` does not say.
SOCKET_NAME = "detection-server.sock"
SOCKET_VARIABLE = "DETECTION_SERVER_SOCKET"

#: A picture's height and width, in pixels; three bytes a pixel, blue, green and red.
Shape = tuple[int, int]
CHANNELS = 3


def socket_path() -> Path:
    """Where the server listens: ``DETECTION_SERVER_SOCKET``, else in the user's
    runtime folder (readable by the user alone), else in /tmp under the user's number."""
    said = os.environ.get(SOCKET_VARIABLE, "").strip()
    if said:
        return Path(said)
    runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if runtime and Path(runtime).is_dir():
        return Path(runtime) / SOCKET_NAME
    return Path("/tmp") / f"detection-server-{os.getuid()}.sock"


class Op(StrEnum):
    """What a request asks."""

    STATUS = auto()
    LOAD = auto()
    FIT = auto()
    DETECT = auto()
    UNLOAD = auto()
    CLASSIFY = auto()
    TEACH = auto()


class On(StrEnum):
    """Where the work is done."""

    GPU = auto()
    CPU = auto()


class Backend(StrEnum):
    """What runs a detection model: PyTorch, or a TensorRT engine built from it."""

    PYTORCH = auto()
    TENSORRT = auto()


class Interpolation(StrEnum):
    """How a picture is scaled: OpenCV's bilinear (``cv2.INTER_LINEAR``)."""

    LINEAR = auto()


class BoxType(StrEnum):
    """The numbers boxes go in: single precision, or half where the model ran in half."""

    FLOAT32 = auto()
    FLOAT16 = auto()

    @property
    def dtype(self) -> np.dtype:
        """Its numpy type, little-endian."""
        return np.dtype("<f4" if self is BoxType.FLOAT32 else "<f2")

    @classmethod
    def of(cls, dtype: np.dtype) -> BoxType:
        """The type boxes of *dtype* go in."""
        return cls.FLOAT16 if np.dtype(dtype).itemsize == 2 else cls.FLOAT32


class Failing(StrEnum):
    """Why a request failed."""

    #: Not a request this protocol knows, or not one of its words.
    BAD_REQUEST = auto()
    #: The device ran out of memory: a smaller batch or image size may go through.
    OUT_OF_MEMORY = auto()
    #: Anything else the work raised.
    FAILED = auto()


class Message(BaseModel):
    """A header: frozen, and nothing in it that is not said here."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Model(Message):
    """How a detection model is run: what it is loaded and detects with."""

    #: The weights' file name, in the server's models folder: "yolo26x.pt".
    weights: str
    on: On
    fp16: bool = False
    tensorrt: bool = False
    img_size: int = 640
    #: The batch a TensorRT engine is built for; any batch runs through PyTorch.
    batch_size: int = 1
    conf: float = 0.05
    iou: float = 0.5
    #: The class indices kept, all when None.
    classes: tuple[int, ...] | None = None
    #: The GPU to run on, by CUDA's number; any free one when None. Different cards can disagree
    #: in a box's last digits: name one where the boxes must be the same run after run.
    gpu: int | None = None


# --- Requests ------------------------------------------------------------------------------


class StatusAsked(Message):
    """What the server is: its protocol, versions, device and models."""

    op: Literal[Op.STATUS] = Op.STATUS


class Load(Message):
    """Load *model*, for detecting with: answered by :class:`Loaded`."""

    op: Literal[Op.LOAD] = Op.LOAD
    model: Model


class Fit(Message):
    """The size *model* scales a picture of *shape* down to before it sees it: answered by
    :class:`Fitted`."""

    op: Literal[Op.FIT] = Op.FIT
    model: Model
    shape: Shape


class Detect(Message):
    """The boxes *model* finds in each of the pictures in the payload, of these *frames*'
    shapes: answered by :class:`Detected`, in the pixels of the pictures *scaled_from* where it
    says them, the sizes they were scaled down from as :class:`Fitted` said."""

    op: Literal[Op.DETECT] = Op.DETECT
    model: Model
    frames: tuple[Shape, ...]
    scaled_from: tuple[Shape, ...] | None = None


class Unload(Message):
    """Free the models loaded *on* a device (any when None), and its memory: :class:`Done`."""

    op: Literal[Op.UNLOAD] = Op.UNLOAD
    on: On | None = None


class Classify(Message):
    """How sure the image classifier in *weights* (a file's path) is of each of its classes, for
    each of the pictures in the payload, of these shapes: answered by :class:`Classified`."""

    op: Literal[Op.CLASSIFY] = Op.CLASSIFY
    weights: str
    on: On
    img_size: int
    pictures: tuple[Shape, ...]


class Teach(Message):
    """Teach an image classifier from *base* (a weights' file name, in the models folder) on the
    pictures in *data* (``train/<class>/…`` and ``val/<class>/…``), working in *work*, and keep
    its best weights at *out*: answered by :class:`Taught`."""

    op: Literal[Op.TEACH] = Op.TEACH
    base: str
    data: str
    work: str
    out: str
    epochs: int
    img_size: int
    batch: int
    on: On
    workers: int


Request = Annotated[StatusAsked | Load | Fit | Detect | Unload | Classify | Teach, Field(discriminator="op")]
REQUEST: TypeAdapter[Request] = TypeAdapter(Request)


# --- Answers -------------------------------------------------------------------------------


class Failure(Message):
    """A request that could not be done, and why."""

    ok: Literal[False] = False
    kind: Failing
    error: str


class Answer(Message):
    """A request done."""

    ok: Literal[True] = True


class Versions(Message):
    """The versions that decide what is found."""

    server: str
    ultralytics: str
    torch: str
    #: The CUDA torch was built for; empty for a build without it.
    cuda: str
    #: The OpenCV it scales pictures with: a client scales them the same with the same one.
    opencv: str


class Status(Answer):
    protocol: int
    versions: Versions
    #: Each GPU's name, by CUDA's number; none when there is none to run on.
    gpus: tuple[str, ...]
    #: Whether TensorRT engines can be built.
    tensorrt: bool
    #: The weights in its models folder.
    weights: tuple[str, ...]
    #: The weights it can fetch when asked for them.
    fetchable: tuple[str, ...]


class Loaded(Answer):
    """A model loaded, and what loading it settled: where it runs, and how."""

    #: Its classes, by index.
    names: dict[int, str]
    stride: int
    #: What it does: "detect", or "obb" for rotated boxes (sent as the boxes around them).
    task: str
    backend: Backend
    on: On
    #: The GPU it was loaded on first, by CUDA's number; None on the CPU.
    gpu: int | None
    fp16: bool
    tensorrt: bool
    #: How many of its detections the server works on at the same time (one a GPU it may run
    #: on): a client keeps as many batches waiting for their answers, and one more being sent,
    #: for every device to be kept at work.
    at_once: int


class Fitted(Answer):
    """The size to scale a picture down to, and how; None where it is not scaled down (it is no
    larger than the model sees, or scaled otherwise): sent as it is."""

    size: Shape | None
    interpolation: Interpolation


class Detected(Answer):
    """How many boxes each picture has; the payload holds them all, picture after picture."""

    rows: tuple[int, ...]
    boxes: BoxType


class Done(Answer):
    pass


class Classified(Answer):
    #: The classifier's classes, by index.
    names: dict[int, str]
    #: For each picture, how sure it is of each class, by index.
    probs: tuple[tuple[float, ...], ...]


class Taught(Answer):
    #: Where its weights were kept.
    weights: str


Answered = TypeVar("Answered", bound=Answer)


# --- On the socket -------------------------------------------------------------------------


class ProtocolError(ConnectionError):
    """What came over the socket is not a message of this protocol."""


def send(sock: socket.socket, header: Message, payload: Sequence[np.ndarray | bytes] = ()) -> None:
    """Send *header* and *payload* (each part's bytes, one after the other) as one message."""
    text = header.model_dump_json().encode()
    parts = [np.ascontiguousarray(part).reshape(-1).view(np.uint8).data if isinstance(part, np.ndarray)
             else memoryview(part) for part in payload]
    sock.sendall(LENGTHS.pack(len(text), sum(part.nbytes for part in parts)) + text)
    for part in parts:
        sock.sendall(part)


def receive(sock: socket.socket) -> tuple[bytes, bytearray] | None:
    """The next message's header and payload; None when the other side closed the socket
    between messages."""
    lengths = _read(sock, LENGTHS.size, at_start=True)
    if lengths is None:
        return None
    header_size, payload_size = LENGTHS.unpack(lengths)
    if header_size > MOST_HEADER or payload_size > MOST_PAYLOAD:
        raise ProtocolError(f"A message of {header_size} + {payload_size} bytes is not one of ours.")
    header = _read(sock, header_size)
    assert header is not None
    payload = bytearray(payload_size)
    _read_into(sock, memoryview(payload))
    return bytes(header), payload


def _read(sock: socket.socket, size: int, at_start: bool = False) -> bytes | None:
    """*size* bytes from *sock*; None when, *at_start*, it closes before the first of them."""
    buffer = bytearray(size)
    return bytes(buffer) if _read_into(sock, memoryview(buffer), at_start) else None


def _read_into(sock: socket.socket, into: memoryview, at_start: bool = False) -> bool:
    """Fill *into* from *sock*; False when, *at_start*, it closes before the first byte."""
    got = 0
    while got < into.nbytes:
        read = sock.recv_into(into[got:])
        if read == 0:
            if got == 0 and at_start:
                return False
            raise ProtocolError("The other side closed the socket in the middle of a message.")
        got += read
    return True


def answer_of(header: bytes, expected: type[Answered]) -> Answered | Failure:
    """The answer in *header*: the *expected* one, or the :class:`Failure` said instead."""
    return _answers(expected).validate_json(header)


@functools.cache
def _answers(expected: type[Answered]) -> TypeAdapter[Answered | Failure]:
    """*expected* or a failure, told apart by ``ok``, which each holds to its own."""
    return TypeAdapter(expected | Failure)


# --- Pictures and boxes --------------------------------------------------------------------


def picture_parts(pictures: Sequence[np.ndarray]) -> tuple[tuple[Shape, ...], list[np.ndarray]]:
    """Each picture's shape, and its bytes as they are sent."""
    for picture in pictures:
        if picture.dtype != np.uint8 or picture.ndim != 3 or picture.shape[2] != CHANNELS:
            raise ValueError(f"A picture is rows of BGR bytes, not an array of {picture.dtype} {picture.shape}.")
    return tuple((int(p.shape[0]), int(p.shape[1])) for p in pictures), [np.ascontiguousarray(p) for p in pictures]


def pictures_in(shapes: Sequence[Shape], payload: bytearray) -> list[np.ndarray]:
    """The pictures of *shapes* in *payload*, read in place."""
    sizes = [height * width * CHANNELS for height, width in shapes]
    if sum(sizes) != len(payload):
        raise ProtocolError(f"Pictures of {sum(sizes)} bytes said, {len(payload)} sent.")
    pictures, at = [], 0
    for (height, width), size in zip(shapes, sizes, strict=True):
        pictures.append(np.frombuffer(payload, np.uint8, size, at).reshape(height, width, CHANNELS))
        at += size
    return pictures


def box_parts(boxes: Sequence[np.ndarray]) -> tuple[tuple[int, ...], BoxType, list[np.ndarray]]:
    """Each picture's boxes as they are sent: how many each, their type, their bytes."""
    kind = BoxType.of(boxes[0].dtype) if boxes else BoxType.FLOAT32
    parts = [np.ascontiguousarray(b.reshape(-1, 6), dtype=kind.dtype) for b in boxes]
    return tuple(len(part) for part in parts), kind, parts


def boxes_in(rows: Sequence[int], kind: BoxType, payload: bytearray) -> list[np.ndarray]:
    """Each picture's boxes in *payload*, *rows* of them each, read in place."""
    values = np.frombuffer(payload, kind.dtype)
    if len(values) != 6 * sum(rows):
        raise ProtocolError(f"{sum(rows)} boxes said, {len(values) / 6:g} sent.")
    boxes, at = [], 0
    for count in rows:
        boxes.append(values[at:at + 6 * count].reshape(count, 6).astype(kind.dtype.newbyteorder("=")))
        at += 6 * count
    return boxes
