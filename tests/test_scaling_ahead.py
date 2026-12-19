"""Frames a client scales down as the model would, then padded here: the same pixels the model
sees, and the same boxes, to the last bit, as frames sent whole. Run against Ultralytics itself."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from detection_server.models import Gpus, Models
from detection_server.protocol import Model, On

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "yolo12n.pt"


@pytest.fixture(scope="module")
def predictor():
    if not WEIGHTS.exists():
        pytest.skip(f"needs {WEIGHTS}")
    models = Models(WEIGHTS.parent, Gpus([]))
    with models.using(Model(weights=WEIGHTS.name, on=On.CPU)) as found:
        yield found.predictor


def _frame(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(height * width)
    frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    cv2.rectangle(frame, (width // 3, height // 3), (width // 2, height // 2), (20, 30, 200), -1)
    return frame


@pytest.mark.parametrize("shape", [(1296, 2304), (1080, 1920), (720, 1280), (1520, 2688)])
def test_a_frame_scaled_ahead_is_what_the_model_would_have_made_of_it(predictor, shape):
    frame = _frame(*shape)
    height, width = predictor.fitted(shape)
    scaled = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

    assert predictor.prepare(scaled).tobytes() == predictor.prepare(frame).tobytes()


def test_and_its_boxes_are_the_same(predictor):
    frames = [_frame(1296, 2304), _frame(1296, 2304)]
    height, width = predictor.fitted((1296, 2304))
    scaled = [cv2.resize(f, (width, height), interpolation=cv2.INTER_LINEAR) for f in frames]

    whole = predictor.inference([predictor.prepare(f) for f in frames], [(1296, 2304)] * 2)
    ahead = predictor.inference([predictor.prepare(f) for f in scaled], [(1296, 2304)] * 2)

    assert [w.numpy().tobytes() for w in whole] == [a.numpy().tobytes() for a in ahead]


def test_a_frame_no_larger_than_the_model_sees_is_not_scaled(predictor):
    assert predictor.fitted((480, 640)) is None
