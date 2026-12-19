"""The detection head's anchors, made once for each size of frame: the same as made each time."""

from __future__ import annotations

import torch
from ultralytics.nn.modules import head
from ultralytics.utils import tal

from detection_server import anchor_cache


def _feats(batch: int) -> list[torch.Tensor]:
    return [torch.zeros(batch, 8, 48, 80), torch.zeros(batch, 8, 24, 40), torch.zeros(batch, 8, 12, 20)]


STRIDES = torch.tensor([8.0, 16.0, 32.0])


def test_the_same_as_made_each_time():
    points, strides = anchor_cache.anchors_once(_feats(8), STRIDES)
    made_points, made_strides = tal.make_anchors(_feats(8), STRIDES)
    assert torch.equal(points, made_points) and torch.equal(strides, made_strides)


def test_a_shorter_batch_of_the_same_frames_has_the_same_ones():
    full = anchor_cache.anchors_once(_feats(8), STRIDES)
    short = anchor_cache.anchors_once(_feats(4), STRIDES)
    assert short[0] is full[0] and short[1] is full[1]


def test_another_size_of_frame_has_its_own():
    other = [torch.zeros(8, 8, 40, 80), torch.zeros(8, 8, 20, 40), torch.zeros(8, 8, 10, 20)]
    points, _ = anchor_cache.anchors_once(other, STRIDES)
    assert torch.equal(points, tal.make_anchors(other, STRIDES)[0])
    assert points.shape != anchor_cache.anchors_once(_feats(8), STRIDES)[0].shape


def test_the_heads_use_it_once_installed():
    anchor_cache.install()
    assert head.make_anchors is anchor_cache.anchors_once
