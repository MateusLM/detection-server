"""A YOLO model, run on frames: frames in, each one's boxes out.

The boxes are rows of ``x1, y1, x2, y2, score, class`` in the frame's own pixels, on the CPU:
what the protocol sends back (:class:`detection_server.protocol.Detected`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from detection_server import anchor_cache, cuda_graph
from detection_server.protocol import Model

anchor_cache.install()


class Predictor:
    """A loaded YOLO *model*, run with *settings*: its thresholds, classes, image size and
    precision."""

    def __init__(self, model: Any, settings: Model, device: str | None = None) -> None:
        self.model = model
        self.settings = settings
        #: The device it is told to run on each time, for a model that cannot be moved to it
        #: (a TensorRT engine); None for one that runs where it was moved, as Ultralytics does.
        self.device = device
        self._fitted: dict[tuple[int, int], tuple[int, int] | None] = {}
        #: Whether full batches are replayed from CUDA graphs (detection_server.cuda_graph), set up
        #: once Ultralytics' own predictor is made, by the first frames run.
        self._graphed = False

    def prepare(self, frame: np.ndarray) -> np.ndarray | None:
        """*frame* as the model is fed it: scaled down and padded by Ultralytics' own step
        (``pre_transform``), so that fed this the model sees exactly what it would have
        made of the frame itself. For the server to do ahead, on threads of its own
        (detection_server.service). None before the model has been run once, its Ultralytics
        predictor not made yet."""
        ultralytics_predictor = getattr(self.model, "predictor", None)
        if ultralytics_predictor is None:
            return None
        return ultralytics_predictor.pre_transform([frame])[0]

    def fitted(self, shape: tuple[int, int]) -> tuple[int, int] | None:
        """The (height, width) a frame of *shape* is scaled down to by :meth:`prepare`, bilinearly,
        before it is padded: by Ultralytics' own reckoning. None where it is not scaled down, or not
        bilinearly, or the model has not run yet."""
        if shape in self._fitted:
            return self._fitted[shape]
        ultralytics_predictor = getattr(self.model, "predictor", None)
        if ultralytics_predictor is None:
            return None
        self._fitted[shape] = self._reckoned(ultralytics_predictor, shape)
        return self._fitted[shape]

    @staticmethod
    def _reckoned(ultralytics_predictor: Any, shape: tuple[int, int]) -> tuple[int, int] | None:
        box = LetterBox(ultralytics_predictor.imgsz, stride=ultralytics_predictor.model.stride)
        if box.interpolation != cv2.INTER_LINEAR:
            return None
        width, height = box.get_params({"img": np.empty((shape[0], shape[1], 3), np.uint8)})["new_unpad"]
        return (int(height), int(width)) if height < shape[0] and width < shape[1] else None

    def inference(self, frames: Sequence[np.ndarray], shapes: Sequence[tuple[int, int]] | None = None
                  ) -> list[torch.Tensor]:
        """Each of *frames*' detections: a tensor of rows ``x1, y1, x2, y2, conf, class``, on
        the CPU. One frame is fed as a frame, not a batch of one, as it always was.

        *shapes* are the (height, width) of the frames *frames* were scaled down from by
        :meth:`prepare`, one each, for the boxes to be scaled back to them as Ultralytics
        scales them from its own: None for frames as they are."""
        for frame in frames:
            if frame is None:
                raise ValueError("Input frame is None; unable to run inference")
        settings = self.settings
        feed: Any = frames[0] if len(frames) == 1 else list(frames)

        with torch.no_grad():
            # YOLO26's head followed by NMS: Ultralytics' own default since 8.4.194.
            results = self.model(
                feed,
                conf=settings.conf,
                iou=settings.iou,
                classes=list(settings.classes) if settings.classes is not None else None,
                quantize=16 if settings.fp16 else None,
                # The size the frame is scaled to before the model sees it, as asked: small
                # objects in a large frame need more than the weights' own default, 640.
                imgsz=settings.img_size,
                verbose=False,
                **({"device": self.device} if self.device is not None else {}),
            )

            if not self._graphed:
                self._graphed = cuda_graph.install(self.model)

            results_iter = results if isinstance(results, (list, tuple)) else [results]

            outputs = []
            for index, result in enumerate(results_iter):
                # An oriented-box model gives rotated boxes (``obb``) and no upright ones:
                # each is sent as the upright rectangle around it.
                boxes = result.boxes if result.boxes is not None else result.obb
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy  # x1, y1, x2, y2
                    if shapes is not None:
                        # Ultralytics scaled them to the frame it was fed, the scaled down
                        # one, from which they go as Ultralytics would have taken them
                        # from its own: the same step, the same floats.
                        xyxy = ops.scale_boxes(result.orig_shape, xyxy.clone(), shapes[index])
                    confs = boxes.conf.unsqueeze(1)
                    classes = boxes.cls.unsqueeze(1)

                    # Off the GPU here, where the batch is waited for anyway.
                    outputs.append(torch.cat([xyxy, confs, classes], dim=1).cpu())
                else:
                    outputs.append(torch.zeros((0, 6)))

        return outputs
