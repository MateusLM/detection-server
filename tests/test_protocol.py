"""Messages over the socket: each arrives as it was sent, pictures and boxes to the last bit."""

from __future__ import annotations

import socket
import struct

import numpy as np
import pytest

from detection_server.protocol import (
    LENGTHS,
    MOST_HEADER,
    REQUEST,
    BoxType,
    Classified,
    Detect,
    Detected,
    Failing,
    Failure,
    Model,
    On,
    ProtocolError,
    Unload,
    answer_of,
    box_parts,
    boxes_in,
    picture_parts,
    pictures_in,
    receive,
    send,
    socket_path,
)

MODEL = Model(weights="yolo26x.pt", on=On.GPU, fp16=True, img_size=1920, classes=(2, 3))


@pytest.fixture
def pair():
    left, right = socket.socketpair(socket.AF_UNIX)
    yield left, right
    left.close()
    right.close()


def test_a_request_and_its_pictures_arrive_as_sent(pair):
    left, right = pair
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 256, (36, 64, 3), dtype=np.uint8), rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)]
    shapes, parts = picture_parts(frames)

    send(left, Detect(model=MODEL, frames=shapes), parts)
    header, payload = receive(right)

    request = REQUEST.validate_json(header)
    assert request == Detect(model=MODEL, frames=((36, 64), (20, 30)))
    assert all(np.array_equal(a, b) for a, b in zip(pictures_in(request.frames, payload), frames, strict=True))


@pytest.mark.parametrize("kind", list(BoxType))
def test_boxes_arrive_to_the_last_bit(pair, kind):
    left, right = pair
    rng = np.random.default_rng(2)
    boxes = [rng.random((3, 6)).astype(kind.dtype), np.zeros((0, 6), kind.dtype), rng.random((1, 6)).astype(kind.dtype)]
    rows, sent_kind, parts = box_parts(boxes)

    send(left, Detected(rows=rows, boxes=sent_kind), parts)
    header, payload = receive(right)

    answer = answer_of(header, Detected)
    assert isinstance(answer, Detected) and answer.boxes is kind
    got = boxes_in(answer.rows, answer.boxes, payload)
    assert [b.tobytes() for b in got] == [b.tobytes() for b in boxes]


def test_a_failure_is_told_from_the_answer_expected(pair):
    left, right = pair
    send(left, Failure(kind=Failing.OUT_OF_MEMORY, error="CUDA out of memory"))
    header, _ = receive(right)

    assert answer_of(header, Classified) == Failure(kind=Failing.OUT_OF_MEMORY, error="CUDA out of memory")


def test_a_request_with_a_word_it_does_not_know_is_refused():
    with pytest.raises(ValueError):
        REQUEST.validate_json(Unload().model_dump_json()[:-1] + ', "more": 1}')


def test_closing_between_messages_ends_the_conversation(pair):
    left, right = pair
    left.close()
    assert receive(right) is None


def test_closing_in_the_middle_of_one_is_an_error(pair):
    left, right = pair
    left.sendall(LENGTHS.pack(10, 0) + b"{")
    left.close()
    with pytest.raises(ProtocolError):
        receive(right)


def test_a_header_too_long_to_be_one_is_refused(pair):
    left, right = pair
    left.sendall(struct.pack(">IQ", MOST_HEADER + 1, 0))
    with pytest.raises(ProtocolError):
        receive(right)


def test_pictures_are_bgr_bytes_only():
    with pytest.raises(ValueError):
        picture_parts([np.zeros((4, 4), np.uint8)])


def test_the_socket_is_where_it_is_said_else_in_the_runtime_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("DETECTION_SERVER_SOCKET", str(tmp_path / "here.sock"))
    assert socket_path() == tmp_path / "here.sock"
    monkeypatch.delenv("DETECTION_SERVER_SOCKET")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert socket_path() == tmp_path / "detection-server.sock"
