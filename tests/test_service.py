"""The server: requests answered over a real socket, in order, models loaded as the GPUs and CPU allow."""

from __future__ import annotations

import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from detection_server import models as models_module
from detection_server import service
from detection_server.models import Gpu, Gpus, LoadedModel, Models
from detection_server.protocol import (
    Backend,
    Detect,
    Detected,
    Done,
    Failing,
    Failure,
    Fit,
    Interpolation,
    Load,
    Loaded,
    Model,
    On,
    StatusAsked,
    Unload,
    answer_of,
    boxes_in,
    picture_parts,
    receive,
    send,
)

GPU = Model(weights="a.pt", on=On.GPU, fp16=True)
OTHER_GPU = Model(weights="b.pt", on=On.GPU)
CPU = Model(weights="a.pt", on=On.CPU)


class _Predictor:
    """Finds one box a frame, over the whole of it; scales frames down to half ahead; takes
    *seconds* a frame wide over 100 px, for detections that end out of order."""

    def __init__(self, settings: Model, device: str) -> None:
        self.settings = settings
        self.device = device
        self.fed: list[tuple[list[np.ndarray], object]] = []
        self.seconds = 0.0

    def prepare(self, frame: np.ndarray) -> np.ndarray | None:
        return frame[::2, ::2]

    def fitted(self, shape):
        """Frames scaled to a quarter of each side, where they are over 100 px wide."""
        return (shape[0] // 4, shape[1] // 4) if shape[1] > 100 else None

    def inference(self, frames, shapes=None):
        """A box over each whole frame, in the pixels of the frame it was scaled down from."""
        self.fed.append((list(frames), shapes))
        sizes = shapes if shapes is not None else [f.shape[:2] for f in frames]
        if any(width > 100 for _, width in sizes):
            time.sleep(self.seconds)
        return [torch.tensor([[0, 0, width, height, 0.5, 2]], dtype=torch.float32) for height, width in sizes]


def _loaded(model: Model, gpu: Gpu | None) -> Loaded:
    return Loaded(names={0: "person", 2: "car"}, stride=32, task="detect", backend=Backend.PYTORCH, on=model.on,
                  gpu=gpu.index if gpu else None, fp16=model.fp16, tensorrt=False, at_once=1)


@pytest.fixture
def loads(monkeypatch):
    """Every model loaded, with the GPU it went on, in order; none from real weights."""
    made: list[tuple[str, int | None]] = []

    def load(model: Model, folder, gpu=None) -> LoadedModel:
        made.append((model.weights, gpu.index if gpu else None))
        return LoadedModel(_Predictor(model, gpu.device if gpu else "cpu"), _loaded(model, gpu))

    monkeypatch.setattr(models_module, "load", load)
    monkeypatch.setattr(Gpu, "free", lambda self: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"Card {index}")
    return made


class TestTheModels:
    def test_one_gpu_holds_one_model_at_a_time(self, loads, tmp_path):
        models = Models(tmp_path, Gpus([0]))
        for model in (GPU, GPU, OTHER_GPU, GPU):
            with models.using(model):
                pass
        assert [name for name, _ in loads] == ["a.pt", "b.pt", "a.pt"]

    def test_a_gpu_may_hold_more_where_it_is_told_it_may(self, loads, tmp_path):
        models = Models(tmp_path, Gpus([0]), models_per_gpu=2)
        for model in (GPU, OTHER_GPU, GPU, OTHER_GPU):
            with models.using(model):
                pass
        assert [name for name, _ in loads] == ["a.pt", "b.pt"]

    def test_a_model_is_loaded_on_every_gpu_and_worked_on_by_all_at_once(self, loads, tmp_path):
        loaded = Models(tmp_path, Gpus([0, 1])).loaded(GPU)
        assert sorted(loads) == [("a.pt", 0), ("a.pt", 1)] and loaded.at_once == 2

    def test_a_model_that_names_its_gpu_runs_there_alone(self, loads, tmp_path):
        pinned = GPU.model_copy(update={"gpu": 1})
        loaded = Models(tmp_path, Gpus([0, 1])).loaded(pinned)
        assert loads == [("a.pt", 1)] and loaded.at_once == 1

    def test_a_gpu_that_is_not_there_is_refused(self, loads, tmp_path):
        with pytest.raises(ValueError, match="no GPU 3"):
            Models(tmp_path, Gpus([0, 1])).loaded(GPU.model_copy(update={"gpu": 3}))

    def test_a_free_gpu_holding_the_model_is_taken_first(self, loads, tmp_path):
        models = Models(tmp_path, Gpus([0, 1]))
        with models.using(OTHER_GPU):  # on GPU 0
            with models.using(GPU):     # GPU 1, the free one
                pass
        with models.using(GPU) as found:
            assert found.predictor.device == "cuda:1"

    def test_a_busy_gpu_is_waited_for(self, tmp_path):
        gpus = Gpus([0])
        order = []

        def second():
            with gpus.one():
                order.append("second")

        with gpus.one():
            waiting = threading.Thread(target=second)
            waiting.start()
            time.sleep(0.05)
            order.append("first")
        waiting.join(timeout=2)
        assert order == ["first", "second"]

    def test_the_cpu_lends_each_request_a_model_of_its_own(self, loads, tmp_path):
        models = Models(tmp_path, Gpus([0]))
        with models.using(CPU) as first, models.using(CPU) as second:
            assert first is not second
        with models.using(CPU) as again:
            assert again in (first, second)
        assert len(loads) == 2

    def test_without_a_gpu_a_model_runs_on_the_cpu_in_full_precision(self, tmp_path):
        assert Models(tmp_path, Gpus([])).resolved(Model(weights="a.pt", on=On.GPU, fp16=True, tensorrt=True)) == CPU

    def test_tensorrt_asked_for_without_it_installed_runs_through_pytorch(self, tmp_path, monkeypatch):
        monkeypatch.setattr(models_module, "tensorrt_installed", lambda: False)
        asked = GPU.model_copy(update={"tensorrt": True})
        assert Models(tmp_path, Gpus([0])).resolved(asked) == GPU

    def test_unloading_the_gpus_loads_them_again_next_time(self, loads, tmp_path):
        models = Models(tmp_path, Gpus([0, 1]))
        models.loaded(GPU)
        models.unload(On.GPU)
        models.loaded(GPU)
        assert len(loads) == 4


def _received(server, frames, model=GPU):
    shapes, parts = picture_parts(frames)
    header = Detect(model=model, frames=shapes).model_dump_json().encode()
    return server.received(header, bytearray(b"".join(p.tobytes() for p in parts)))


class TestDetecting:
    def test_a_loaded_models_frames_are_scaled_down_as_they_arrive(self, loads, tmp_path):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        server.models.loaded(GPU)
        received = _received(server, [np.zeros((40, 60, 3), np.uint8)] * 2)
        assert received.prepared is not None and [f.result().shape for f in received.prepared] == [(20, 30, 3)] * 2

        answer, _ = server.answer(received)
        fed, shapes = server.models.gpus.all[0].held[GPU].predictor.fed[-1]
        assert [f.shape for f in fed] == [(20, 30, 3)] * 2 and shapes == [(40, 60)] * 2
        assert answer.rows == (1, 1)

    def test_a_model_not_loaded_yet_has_them_scaled_down_in_its_turn(self, loads, tmp_path):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        received = _received(server, [np.zeros((40, 60, 3), np.uint8)])
        assert received.prepared is None
        assert server.answer(received)[0].rows == (1,)

    def test_frames_of_several_sizes_go_as_they_are(self, loads, tmp_path):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        server.answer(_received(server, [np.zeros((40, 60, 3), np.uint8), np.zeros((20, 20, 3), np.uint8)]))
        fed, shapes = server.models.gpus.all[0].held[GPU].predictor.fed[-1]
        assert [f.shape for f in fed] == [(40, 60, 3), (20, 20, 3)] and shapes is None

    def test_a_model_that_ran_out_of_memory_says_so(self, loads, tmp_path, monkeypatch):
        def full(*_, **__):
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

        monkeypatch.setattr(_Predictor, "inference", full)
        server = service.Server(tmp_path, gpus=Gpus([0]))
        answer, _ = server.answer(_received(server, [np.zeros((4, 4, 3), np.uint8)]))
        assert isinstance(answer, Failure) and answer.kind is Failing.OUT_OF_MEMORY

    def test_pictures_that_are_not_what_was_said_are_a_bad_request(self, loads, tmp_path):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        header = Detect(model=GPU, frames=((4, 4),)).model_dump_json().encode()
        answer, _ = server.answer(server.received(header, bytearray(10)))
        assert isinstance(answer, Failure) and answer.kind is Failing.BAD_REQUEST


class TestScaledAhead:
    def test_the_size_a_frame_is_scaled_to_is_the_models(self, loads, tmp_path):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        answer, _ = server.answer(server.received(Fit(model=GPU, shape=(400, 800)).model_dump_json().encode(),
                                                  bytearray()))
        assert answer.size == (100, 200) and answer.interpolation is Interpolation.LINEAR

    def test_frames_scaled_ahead_are_answered_in_the_pixels_they_came_from(self, loads, tmp_path):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        server.models.loaded(GPU)
        shapes, parts = picture_parts([np.zeros((100, 200, 3), np.uint8)] * 2)
        header = Detect(model=GPU, frames=shapes, scaled_from=((400, 800),) * 2).model_dump_json().encode()
        answer, payload = server.answer(server.received(header, bytearray(b"".join(p.tobytes() for p in parts))))
        assert answer.rows == (1, 1)
        assert boxes_in(answer.rows, answer.boxes, bytearray(b"".join(p.tobytes() for p in payload)))[0].tolist() \
            == [[0, 0, 800, 400, 0.5, 2]]

    @pytest.mark.parametrize(("frames", "scaled_from"), [
        ([(100, 190)] * 2, ((400, 800),) * 2),        # not the size the model scales them to
        ([(100, 200)] * 2, ((400, 800),)),             # a size each, not said
        ([(100, 200), (50, 100)], ((400, 800), (200, 400))),  # of several sizes
    ])
    def test_frames_scaled_otherwise_are_refused(self, loads, tmp_path, frames, scaled_from):
        server = service.Server(tmp_path, gpus=Gpus([0]))
        server.models.loaded(GPU)
        shapes, parts = picture_parts([np.zeros((*shape, 3), np.uint8) for shape in frames])
        header = Detect(model=GPU, frames=shapes, scaled_from=scaled_from).model_dump_json().encode()
        answer, _ = server.answer(server.received(header, bytearray(b"".join(p.tobytes() for p in parts))))
        assert isinstance(answer, Failure) and answer.kind is Failing.BAD_REQUEST


class TestOverTheSocket:
    @pytest.fixture
    def serving(self, loads, tmp_path):
        """A server on two GPUs, listening; its path and itself."""
        server = service.Server(tmp_path, gpus=Gpus([0, 1]))
        path = tmp_path / "server.sock"
        threading.Thread(target=service.serve, args=(server, path), daemon=True).start()
        for _ in range(200):
            if path.exists():
                break
            time.sleep(0.01)
        return path, server

    def _ask(self, path, request, payload=()):
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path))
            send(client, request, payload)
            return receive(client)

    def test_the_socket_is_the_users_alone(self, serving):
        assert serving[0].stat().st_mode & 0o777 == 0o600

    def test_a_load_then_a_detection(self, serving):
        path, _ = serving
        header, _ = self._ask(path, Load(model=GPU))
        assert answer_of(header, Loaded).at_once == 2

        shapes, parts = picture_parts([np.full((48, 64, 3), 7, np.uint8)])
        header, payload = self._ask(path, Detect(model=GPU, frames=shapes), parts)
        answer = answer_of(header, Detected)
        assert boxes_in(answer.rows, answer.boxes, payload)[0].tolist() == [[0, 0, 64, 48, 0.5, 2]]

    def test_detections_worked_on_side_by_side_are_answered_in_the_order_asked(self, serving):
        path, server = serving
        server.models.loaded(GPU)
        for gpu in server.gpus.all:
            gpu.held[GPU].predictor.seconds = 0.2  # the wide frames take longest
        sizes = [(10, 200), (10, 20), (12, 200), (12, 20), (14, 20)]
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path))
            for height, width in sizes:
                shapes, parts = picture_parts([np.zeros((height, width, 3), np.uint8)])
                send(client, Detect(model=GPU, frames=shapes), parts)
            got = []
            for _ in sizes:
                header, payload = receive(client)
                answer = answer_of(header, Detected)
                got.append(tuple(int(v) for v in boxes_in(answer.rows, answer.boxes, payload)[0][0, 2:4]))
        assert got == [(width, height) for height, width in sizes]
        assert all(len(gpu.held[GPU].predictor.fed) > 1 for gpu in server.gpus.all), "both GPUs at work"

    def test_a_connections_detections_on_the_cpu_are_worked_on_one_at_a_time(self, serving, monkeypatch):
        path, server = serving
        at_once, most = [0], [0]
        real_answer = server.answer

        def answer(received):
            at_once[0] += 1
            most[0] = max(most[0], at_once[0])
            time.sleep(0.05)
            try:
                return real_answer(received)
            finally:
                at_once[0] -= 1

        monkeypatch.setattr(server, "answer", answer)
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path))
            for _ in range(4):
                shapes, parts = picture_parts([np.zeros((10, 20, 3), np.uint8)])
                send(client, Detect(model=CPU, frames=shapes), parts)
            answers = [answer_of(receive(client)[0], Detected) for _ in range(4)]
        assert all(isinstance(a, Detected) for a in answers) and most[0] == 1

    def test_anything_else_waits_for_the_detections_before_it(self, serving, monkeypatch):
        path, server = serving
        server.models.loaded(GPU)
        for gpu in server.gpus.all:
            gpu.held[GPU].predictor.seconds = 0.2
        let_go: list[float] = []
        detected_by: list[float] = []
        real_answer = server.answer

        def answer(received):
            answered = real_answer(received)
            if isinstance(received.request, Detect):
                detected_by.append(time.monotonic())
            return answered

        monkeypatch.setattr(server, "answer", answer)
        monkeypatch.setattr(server.models, "unload", lambda on: let_go.append(time.monotonic()))
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path))
            shapes, parts = picture_parts([np.zeros((10, 200, 3), np.uint8)])
            send(client, Detect(model=GPU, frames=shapes), parts)
            send(client, Unload(on=On.GPU))
            detected, unloaded = receive(client), receive(client)
        assert isinstance(answer_of(detected[0], Detected), Detected) and answer_of(unloaded[0], Done) == Done()
        assert detected_by[0] <= let_go[0]

    def test_something_not_a_request_is_answered_as_a_bad_one(self, serving):
        header, _ = self._ask(serving[0], SimpleNamespace(model_dump_json=lambda: '{"op": "fly"}'))
        assert answer_of(header, Done).kind is Failing.BAD_REQUEST

    def test_the_status_says_what_the_server_is(self, serving, monkeypatch):
        monkeypatch.setattr(service.machine, "status", lambda folder, gpus: Done())
        header, _ = self._ask(serving[0], StatusAsked())
        assert answer_of(header, Done) == Done()

    def test_a_second_server_on_the_same_socket_is_refused(self, serving):
        with pytest.raises(SystemExit):
            service._listening(serving[0])


class TestTheMachine:
    def test_the_weights_held_are_told_from_those_it_can_fetch(self, tmp_path, monkeypatch):
        (tmp_path / "yolo26x.pt").write_bytes(b"")
        (tmp_path / "notes.txt").write_text("")
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"Card {index}")
        status = service.machine.status(tmp_path, Gpus([0, 1]))
        assert status.weights == ("yolo26x.pt",) and status.gpus == ("Card 0", "Card 1")
        assert "yolo26n.pt" in status.fetchable and not any("-seg" in name for name in status.fetchable)
