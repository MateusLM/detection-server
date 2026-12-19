"""The share of each GPU's memory the server holds itself to, and the GPUs it is told to work on."""

from __future__ import annotations

import pytest

from detection_server import __main__ as main


@pytest.mark.parametrize(("said", "held"), [("0.35", 0.35), ("", None), ("all", None), ("1.5", None), ("0", None)])
def test_a_server_holds_itself_to_the_share_of_the_gpu_said(monkeypatch, said, held):
    """A second server beside the first, on the same GPU, runs out of its memory itself first."""
    asked = []
    monkeypatch.setenv(main.GPU_SHARE, said)
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(main.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(main.torch.cuda, "set_per_process_memory_fraction",
                        lambda share, gpu: asked.append((share, gpu)))
    assert main.share_the_gpu() == held
    assert asked == ([(held, 0), (held, 1)] if held is not None else []), "each GPU's"


def test_without_a_gpu_nothing_is_held(monkeypatch):
    monkeypatch.setenv(main.GPU_SHARE, "0.35")
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    assert main.share_the_gpu() is None


def test_the_gpus_said_are_read_as_their_numbers():
    assert main._numbers("0,1") == (0, 1) and main._numbers("2") == (2,)
