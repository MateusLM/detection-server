"""The detection head's anchor points, made once for each size of frame.

The anchors are the centres of the head's grid cells: they depend on the feature maps'
heights and widths, their strides, type and device, and not on how many frames the
batch holds. Ultralytics' head makes them again whenever its input's shape changes,
and the batch size is part of that shape: batches cut short (at the end of a video, say)
have the next full one make them again, a tenth of the inference thread's time on busy
footage. Kept here by what they depend on, they come out the same, tensor for tensor.
"""

from __future__ import annotations

from typing import Any

import torch
from ultralytics.nn.modules import head
from ultralytics.utils import tal

#: Anchors and strides made, by what they depend on. The strides tensor is kept with
#: them, so its id is not reused for another while the key holds it.
_made: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def anchors_once(feats, strides, grid_cell_offset: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """``tal.make_anchors``, made once for each set of feature map sizes."""
    if not isinstance(feats, (list, tuple)) or not torch.is_tensor(strides):
        return tal.make_anchors(feats, strides, grid_cell_offset)
    first = feats[0]
    key = (tuple(tuple(f.shape[2:]) for f in feats), id(strides), grid_cell_offset, first.dtype, first.device)
    made = _made.get(key)
    if made is None:
        made = (*tal.make_anchors(feats, strides, grid_cell_offset), strides)
        _made[key] = made
    return made[0], made[1]


def install() -> None:
    """Have the detection heads use :func:`anchors_once`."""
    head.make_anchors = anchors_once
