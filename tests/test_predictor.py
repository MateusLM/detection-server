"""What the predictor gives back, from both kinds of model it can be given.

A standard model answers with upright boxes. An oriented-box model answers with rotated
ones and no upright boxes at all: reading only ``result.boxes``, every frame of it would
come back empty without a word said.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from detection_server.predictor import Predictor
from detection_server.protocol import Model, On


class _Boxes:
    """The fields of an Ultralytics ``Boxes`` or ``OBB`` the predictor reads."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)

    def __len__(self):
        return len(self.conf)


class _Model:
    """Answers every frame with *result*, and remembers how it was called."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, feed, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


def _predictor(model, img_size=640):
    return Predictor(model, Model(weights="yolo26x-obb.pt", on=On.CPU, img_size=img_size))


FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)


class TestAnOrientedBoxModel:
    def test_its_rotated_boxes_come_back_as_upright_ones(self):
        obb = _Boxes([[100, 200, 140, 220], [500, 600, 520, 660]], [0.9, 0.6], [10, 9])
        model = _Model(SimpleNamespace(boxes=None, obb=obb))

        outputs = _predictor(model).inference([FRAME])

        assert outputs[0].shape == (2, 6)
        assert outputs[0][:, :4].tolist() == [[100, 200, 140, 220], [500, 600, 520, 660]]
        assert outputs[0][:, 4].tolist() == pytest.approx([0.9, 0.6])
        assert outputs[0][:, 5].tolist() == [10, 9]

    def test_a_frame_with_nothing_in_it_is_empty_rather_than_an_error(self):
        empty = _Boxes(np.zeros((0, 4)), [], [])
        model = _Model(SimpleNamespace(boxes=None, obb=empty))

        outputs = _predictor(model).inference([FRAME])

        assert outputs[0].shape == (0, 6)


class TestAStandardModel:
    def test_its_boxes_are_read_as_before(self):
        boxes = _Boxes([[10, 20, 30, 40]], [0.5], [2])
        model = _Model(SimpleNamespace(boxes=boxes, obb=None))

        outputs = _predictor(model).inference([FRAME])

        assert outputs[0].tolist() == [[10, 20, 30, 40, 0.5, 2]]


class TestTheImageSize:
    def test_the_frame_is_scaled_to_the_size_the_run_asked_for(self):
        """It was left to the weights' default, 640, whatever the run said."""
        model = _Model(SimpleNamespace(boxes=None, obb=None))

        _predictor(model, img_size=1920).inference([FRAME])

        assert model.calls[0]["imgsz"] == 1920


class TestFedFramesScaledDownAhead:
    """Frames scaled down ahead as Ultralytics would (``prepare``): the boxes come back in
    the scaled frame's pixels and go back to the frame's as Ultralytics takes them from its
    own (``scale_boxes``)."""

    def test_the_boxes_are_in_the_frames_pixels(self):
        # A 640x384 feed made from a 2304x1296 frame: 12 px of padding above and below.
        boxes = _Boxes([[64, 12, 128, 48]], [0.5], [0])
        model = _Model(SimpleNamespace(boxes=boxes, obb=None, orig_shape=(384, 640)))

        outputs = _predictor(model).inference([np.zeros((384, 640, 3), np.uint8)], [(1296, 2304)])

        assert outputs[0][0, :4].tolist() == pytest.approx([230.4, 0.0, 460.8, 129.6])

    def test_without_the_frames_sizes_they_are_as_the_model_gave_them(self):
        boxes = _Boxes([[64, 12, 128, 48]], [0.5], [0])
        model = _Model(SimpleNamespace(boxes=boxes, obb=None, orig_shape=(384, 640)))

        outputs = _predictor(model).inference([np.zeros((384, 640, 3), np.uint8)])

        assert outputs[0][0, :4].tolist() == [64, 12, 128, 48]

    def test_before_the_model_has_run_there_is_nothing_to_scale_with(self):
        assert _predictor(_Model(None)).prepare(FRAME) is None

    def test_the_scaling_is_ultralytics_own(self):
        made = []
        model = _Model(None)
        model.predictor = SimpleNamespace(pre_transform=lambda frames: made.append(frames) or ["scaled"])

        assert _predictor(model).prepare(FRAME) == "scaled"
        assert made[0][0] is FRAME


class TestFeeding:
    def test_one_frame_is_fed_as_a_frame_and_several_as_a_batch(self):
        fed = []
        nothing = SimpleNamespace(boxes=None, obb=None)
        predictor = _predictor(lambda feed, **kwargs: fed.append(feed) or [nothing, nothing])

        predictor.inference([FRAME])
        predictor.inference([FRAME, FRAME])

        assert fed[0] is FRAME and isinstance(fed[1], list) and len(fed[1]) == 2

    def test_the_settings_asked_for_are_the_ones_run(self):
        model = _Model(SimpleNamespace(boxes=None, obb=None))
        predictor = Predictor(model, Model(weights="w.pt", on=On.CPU, conf=0.2, iou=0.6, classes=(2, 7)))

        predictor.inference([FRAME])

        assert {k: model.calls[0][k] for k in ("conf", "iou", "classes", "quantize")} == {
            "conf": 0.2, "iou": 0.6, "classes": [2, 7], "quantize": None}
