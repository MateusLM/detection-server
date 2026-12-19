"""The model's forward pass for a full batch, recorded once as a CUDA graph and replayed.

Run eagerly, the model is launched from Python one layer at a time: on busy footage about
half of the inference thread's time, all of it holding the interpreter lock, the GPU a
third busy. Replayed, the GPU runs the same kernels in the same order from one call, and
the thread leaves the lock to the others: the same outputs, bit for bit.

A shape is recorded once it has come :data:`RECORD_AFTER` times: a run's full batches,
not the short ones its clips end on, which go on as before, as does anything asked of
the model beyond a plain forward pass. A graph that cannot be recorded leaves the model
as it was for the rest of the process.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import torch
from loguru import logger

#: How many times a shape is fed before it is recorded: a run's full batch soon is, the
#: short batch at the end of each clip seldom the same twice running.
RECORD_AFTER = 3

#: The most shapes recorded, each holding its own memory on the GPU.
MAX_GRAPHS = 2

#: Eager runs of a shape on a side stream before it is recorded, as CUDA asks.
WARM_UP = 3


class GraphedForward:
    """A model's forward, *eager*, replayed from a CUDA graph for the shapes recorded.

    What a replay returns is the graph's own output, written again by the next replay:
    the model's caller (Ultralytics' predictor, one batch at a time) is done with it by
    then.
    """

    def __init__(self, eager: Callable[..., Any]) -> None:
        self.eager = eager
        self.seen: Counter[tuple[Any, ...]] = Counter()
        self.graphs: dict[tuple[Any, ...], tuple[torch.cuda.CUDAGraph, torch.Tensor, Any]] = {}
        self.broken = False

    def __call__(self, im: torch.Tensor, augment: bool = False, embed: list | None = None, **kwargs: Any) -> Any:
        if augment or embed or any(kwargs.values()) or self.broken or not im.is_cuda:
            return self.eager(im, augment=augment, embed=embed, **kwargs)
        key = (tuple(im.shape), im.dtype, im.device)
        made = self.graphs.get(key)
        if made is None:
            self.seen[key] += 1
            if self.seen[key] < RECORD_AFTER or len(self.graphs) >= MAX_GRAPHS:
                return self.eager(im, augment=augment, embed=embed, **kwargs)
            try:
                made = self.graphs[key] = self._record(im)
            except Exception as exc:  # noqa: BLE001 - the model as it was is always there
                logger.warning("The model's forward could not be recorded as a CUDA graph ({}): run as it is", exc)
                self.broken = True
                return self.eager(im, augment=augment, embed=embed, **kwargs)
            logger.info("The model's forward is replayed from a CUDA graph for batches of {}", key[0])
        graph, static_in, static_out = made
        static_in.copy_(im)
        graph.replay()
        return static_out

    def _record(self, im: torch.Tensor) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, Any]:
        static_in = im.clone()
        main = torch.cuda.current_stream(im.device)
        side = torch.cuda.Stream(device=im.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            for _ in range(WARM_UP):
                self.eager(static_in)
        main.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = self.eager(static_in)
        return graph, static_in, static_out


def install(ultralytics_model: Any) -> bool:
    """Have *ultralytics_model*'s PyTorch backend replay full batches from CUDA graphs,
    once its predictor is made; whether it now does."""
    predictor = getattr(ultralytics_model, "predictor", None)
    autobackend = getattr(predictor, "model", None)
    backend = getattr(autobackend, "backend", None)
    if backend is None or getattr(autobackend, "format", None) != "pt" or not torch.cuda.is_available():
        return False
    if not isinstance(backend.forward, GraphedForward):
        backend.forward = GraphedForward(backend.forward)
    return True
