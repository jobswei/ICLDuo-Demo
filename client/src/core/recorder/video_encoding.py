from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import numpy as np

DATASET_VIDEO_GOP_SIZE = 30


def dataset_h264_ffmpeg_params(*, threads: int | None = 1) -> list[str]:
    """Return the fixed H.264 output parameters required by EVA datasets."""
    params = ["-preset", "ultrafast"]
    if threads is not None:
        params.extend(["-threads", str(threads)])
    params.extend(
        [
            "-g",
            str(DATASET_VIDEO_GOP_SIZE),
            "-keyint_min",
            str(DATASET_VIDEO_GOP_SIZE),
            "-sc_threshold",
            "0",
            "-movflags",
            "+faststart",
        ]
    )
    return params


def write_h264_video_pyav(path: Path, frames: Iterable[np.ndarray], fps: float) -> None:
    """Encode collection video in-process, avoiding a fork of the live controller."""
    import av

    rate = Fraction(str(fps))
    time_base = 1 / rate
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
        stream = None
        for index, pixels in enumerate(frames):
            image = np.ascontiguousarray(pixels)
            if stream is None:
                stream = container.add_stream("libx264", rate=rate)
                stream.width = image.shape[1]
                stream.height = image.shape[0]
                stream.pix_fmt = "yuv420p"
                stream.codec_context.thread_count = 1
                stream.codec_context.gop_size = DATASET_VIDEO_GOP_SIZE
                stream.options = {
                    "preset": "ultrafast",
                    "crf": "23",
                    "keyint_min": str(DATASET_VIDEO_GOP_SIZE),
                    "sc_threshold": "0",
                }
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index
            frame.time_base = time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        if stream is not None:
            for packet in stream.encode():
                container.mux(packet)


__all__ = ["DATASET_VIDEO_GOP_SIZE", "dataset_h264_ffmpeg_params", "write_h264_video_pyav"]
