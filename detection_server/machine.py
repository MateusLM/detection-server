"""What this machine can detect with: its GPU, whether TensorRT is there, and the weights."""

from __future__ import annotations

import importlib.util
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import torch
from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES

from detection_server import __version__
from detection_server.models import Gpus
from detection_server.protocol import PROTOCOL, Status, Versions

#: The weights files the models folder may hold.
WEIGHTS_SUFFIXES = (".pt", ".engine", ".onnx")
#: Ultralytics' assets that are not upright-box detectors: kept out of the list. The
#: oriented-box ("obb") ones stay: their rotated boxes are sent as the upright boxes around them.
NOT_DETECTORS = ("seg", "cls", "pose", "world", "oiv7", "sam", "nas", "rtdetr", "FastSAM", "mobile",
                 "calibration", "sppu", "tinyu")


def status(folder: Path, gpus: Gpus) -> Status:
    """The server as it is now, working on *gpus* with the weights in *folder*."""
    return Status(protocol=PROTOCOL, versions=_versions(), gpus=gpus.names,
                  # Looked for, not imported: importing it is slow and can fail noisily.
                  tensorrt=importlib.util.find_spec("tensorrt") is not None,
                  weights=weights_in(folder), fetchable=fetchable())


def weights_in(folder: Path) -> tuple[str, ...]:
    """The weights files in *folder*."""
    return tuple(f.name for f in sorted(folder.iterdir()) if f.suffix in WEIGHTS_SUFFIXES) if folder.is_dir() else ()


def fetchable() -> tuple[str, ...]:
    """The detection models Ultralytics can fetch, the newest first."""
    return tuple(sorted((str(n) for n in GITHUB_ASSETS_NAMES
                         if str(n).endswith(".pt") and not any(s in str(n) for s in NOT_DETECTORS)), reverse=True))


def _versions() -> Versions:
    try:
        ultralytics = version("ultralytics")
    except PackageNotFoundError:
        ultralytics = ""
    return Versions(server=__version__, ultralytics=ultralytics, torch=torch.__version__,
                    cuda=torch.version.cuda or "", opencv=cv2.__version__)
