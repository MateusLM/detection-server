# detection-server

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) behind a Unix socket: a client sends
pictures and gets back the boxes found in them. It can also teach an image classifier on sorted
pictures and ask it about others.

It knows nothing about what its clients do with the answers. A client of any kind talks to it over
the small protocol in [`detection_server/protocol.py`](detection_server/protocol.py). That file is
under the MIT licence so that any client can carry a copy of it; the rest of the server is under the
AGPL-3.0, as Ultralytics is.

## Running it

```bash
uv venv --python 3.11 && uv pip install -e .     # or: pip install -e .
mkdir -p models                                    # the weights; fetched there when missing
.venv/bin/detection-server                         # listens on $XDG_RUNTIME_DIR/detection-server.sock
scripts/install-service.sh                         # once: as a user service, started with the machine
```

Options:

| Option | Default | What it does |
|---|---|---|
| `--socket PATH` | `$DETECTION_SERVER_SOCKET`, else the user's runtime folder | Where it listens. The socket is the user's alone (0600). |
| `--models DIR` | `./models` | Where the weights are kept. |
| `--gpus 0,1` | every GPU CUDA sees | The GPUs it works on. |
| `--models-per-gpu N` | 1 | How many detection models a GPU holds before the one used least lately is freed. |
| `--read-ahead N` | 1 | Requests a connection has read beyond those being worked on. |
| `--preparing-threads N` | up to 8 | Threads scaling frames down for the model. |
| `--cpu-threads N` | torch's own choice | Threads a model on the CPU runs on, leaving the rest of the machine free. |

Setting `DETECTION_SERVER_GPU_SHARE=0.3` holds it to that share of each GPU's memory, so that a
second server on the same GPUs runs out of memory before it takes what the first one uses.

## How it works

- **Requests on a connection are answered in the order they came.**
- **Detections run side by side**, one batch per GPU. A model asked for runs on a free GPU that
  holds it, else on any free GPU, which loads it.
- **Anything other than a detection waits its turn.** A load, unload, classification or teaching
  waits for the detections asked before it, and those asked after it wait for it.
- **A client can keep several batches in flight.** `Loaded.at_once` says how many detections the
  server works on at once. With that many batches waiting for answers, plus one more being sent,
  every GPU stays busy and the next batch is received and made ready meanwhile.
- **Frames can be sent pre-scaled.** A client may scale its frames down as the model would, at the
  size `Fit` gives for its frame size, and send them with the sizes they came from. That is far
  fewer bytes. The boxes are the same to the last bit, as `tests/test_scaling_ahead.py` checks,
  provided the client scales with the same OpenCV as the server (`Versions.opencv`).
- **The CPU runs requests side by side too**, each with a model of its own.

## Exactness

The packages that decide what the model finds are pinned exactly in `pyproject.toml`. Changing any of
them can change a box in its last digits, or more. So can running on a different kind of GPU:
identical cards give identical boxes. Where boxes must be the same run after run, name the GPU in
the request (`Model.gpu`).

## Licence

AGPL-3.0 (see `LICENSE`), except `detection_server/protocol.py`, which is MIT.
