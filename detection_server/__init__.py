"""A detection server: Ultralytics YOLO behind a Unix socket.

A client sends pictures and gets back the boxes found in them, or has an image classifier
taught and asked (detection_server.protocol). The server knows nothing of what its clients do
with the answers.
"""

__version__ = "1.0.1"
