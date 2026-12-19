"""Full batches replayed from a CUDA graph; everything else run as it was."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from detection_server import cuda_graph
from detection_server.cuda_graph import RECORD_AFTER, GraphedForward


class _Eager:
    def __init__(self):
        self.calls = []

    def __call__(self, im, **kwargs):
        self.calls.append((tuple(im.shape), kwargs))
        return im * 2


def test_on_the_cpu_the_model_runs_as_it_was():
    eager = _Eager()
    out = GraphedForward(eager)(torch.ones(8, 3, 4, 4))
    assert torch.equal(out, torch.full((8, 3, 4, 4), 2.0)) and len(eager.calls) == 1


def test_anything_asked_beyond_a_plain_forward_reaches_the_model_as_it_was():
    eager = _Eager()
    graphed = GraphedForward(eager)
    graphed(torch.ones(1, 3, 4, 4), augment=True)
    graphed(torch.ones(1, 3, 4, 4), visualize=True)
    assert [call[1] for call in eager.calls] == [
        {"augment": True, "embed": None}, {"augment": False, "embed": None, "visualize": True}]


def test_a_model_that_is_not_pytorch_is_left_alone():
    backend = SimpleNamespace(forward=len)
    model = SimpleNamespace(predictor=SimpleNamespace(model=SimpleNamespace(format="onnx", backend=backend)))
    assert cuda_graph.install(model) is False
    assert model.predictor.model.backend.forward is len


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestOnTheGpu:
    def _model(self):
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.SiLU(),
                                   torch.nn.Conv2d(8, 4, 3, padding=1)).cuda().eval()

    def test_a_shape_fed_often_enough_is_replayed_the_same_bit_for_bit(self):
        model = self._model()
        graphed = GraphedForward(lambda im, **kwargs: model(im))
        batches = [torch.rand(8, 3, 32, 48, device="cuda") for _ in range(RECORD_AFTER + 3)]
        with torch.no_grad():
            want = [model(b).clone() for b in batches]
            got = [graphed(b).clone() for b in batches]
        assert all(torch.equal(w, g) for w, g in zip(want, got, strict=True))
        assert len(graphed.graphs) == 1

    def test_a_shape_recorded_still_runs_as_it_was_when_more_is_asked(self):
        model = self._model()
        calls = []
        graphed = GraphedForward(lambda im, **kwargs: calls.append(kwargs) or model(im))
        with torch.no_grad():
            for _ in range(RECORD_AFTER + 1):
                graphed(torch.rand(8, 3, 32, 48, device="cuda"))
            before = len(calls)
            graphed(torch.rand(8, 3, 32, 48, device="cuda"), augment=True)
        assert len(calls) == before + 1 and calls[-1]["augment"] is True

    def test_a_short_batch_now_and_then_is_never_recorded(self):
        model = self._model()
        graphed = GraphedForward(lambda im, **kwargs: model(im))
        with torch.no_grad():
            graphed(torch.rand(3, 3, 32, 48, device="cuda"))
        assert graphed.graphs == {}
