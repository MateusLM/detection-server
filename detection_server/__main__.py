"""``detection-server``: the server, answering on its socket until stopped."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from loguru import logger

from detection_server import __version__
from detection_server.protocol import socket_path
from detection_server.service import Server, Settings, serve

#: Where the weights are kept when ``--models`` does not say: beside the package.
MODELS = Path(__file__).resolve().parent.parent / "models"

#: The share of the GPU's memory the server may take (0 to 1), where it is not all of it.
GPU_SHARE = "DETECTION_SERVER_GPU_SHARE"


def share_the_gpu() -> float | None:
    """Hold the server to its share of each GPU's memory, as ``DETECTION_SERVER_GPU_SHARE`` says
    (0 to 1): a second server on the same GPUs runs out of memory itself before it takes what
    the first one works with. The share held; None for all of it, with none said, a share
    that is not one, or no GPU."""
    said = os.environ.get(GPU_SHARE, "").strip()
    try:
        share = float(said) if said else None
    except ValueError:
        share = None
    if share is None or not 0 < share < 1 or not torch.cuda.is_available():
        return None
    for index in range(torch.cuda.device_count()):
        torch.cuda.set_per_process_memory_fraction(share, index)
    logger.info("Holding the server to {:.0%} of each GPU's memory", share)
    return share


def main() -> None:
    parser = argparse.ArgumentParser("detection-server", description=__doc__)
    parser.add_argument("--socket", type=Path, default=socket_path(), help="where to listen")
    parser.add_argument("--models", type=Path, default=MODELS, help="the folder the weights are in")
    defaults = Settings()
    parser.add_argument("--gpus", type=_numbers, default=None,
                        help="the GPUs to work on, by CUDA's number (0,1); every one it sees when not said")
    parser.add_argument("--models-per-gpu", type=int, default=defaults.models_per_gpu,
                        help="the detection models a GPU may hold before the one used least lately is let go")
    parser.add_argument("--read-ahead", type=int, default=defaults.read_ahead,
                        help="the requests of a connection read beyond those being worked on")
    parser.add_argument("--preparing-threads", type=int, default=defaults.preparing_threads,
                        help="the threads scaling frames down for the model")
    parser.add_argument("--cpu-threads", type=int, default=None,
                        help="the threads a model on the CPU runs on, leaving the rest to the machine; "
                             "torch's own choice when not said")
    args = parser.parse_args()
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    settings = Settings(gpus=args.gpus, models_per_gpu=args.models_per_gpu, read_ahead=args.read_ahead,
                        preparing_threads=args.preparing_threads)
    logger.info("detection-server {}, weights in {}", __version__, args.models)
    share_the_gpu()
    serve(Server(args.models, settings), args.socket)


def _numbers(said: str) -> tuple[int, ...]:
    """``0,1`` as the GPUs numbered 0 and 1."""
    return tuple(int(part) for part in said.split(",") if part.strip())


if __name__ == "__main__":
    main()
