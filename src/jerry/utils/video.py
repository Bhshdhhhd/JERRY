"""Video helpers."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def to_h264(path, crf: int = 24) -> bool:
    """Re-encode an OpenCV-written video (MPEG-4 Part 2) to H.264 in place, so that browsers and GitHub
    can play it and the file is smaller. Needs ffmpeg on PATH; returns False (file unchanged) without it."""
    path = Path(path)
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found: kept the MPEG-4 video (install ffmpeg for a smaller, browser-playable H.264 file)")
        return False
    tmp = path.with_suffix(".h264.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(path)
    return True
