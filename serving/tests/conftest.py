import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def clip(tmp_path_factory) -> Path:
    """Two 2.5 s shots at 29.97 fps with stereo sound; 150 frames of 192x108."""
    path = tmp_path_factory.mktemp("media") / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "testsrc2=s=192x108:r=30000/1001", "-f", "lavfi", "-i", "smptebars=s=192x108:r=30000/1001",
         "-f", "lavfi", "-i", "sine=440:d=5.005",
         "-filter_complex",
         "[0:v]trim=end_frame=75,setpts=PTS-STARTPTS[a];[1:v]trim=end_frame=75,setpts=PTS-STARTPTS[b];"
         "[a][b]concat=n=2:v=1[v]",
         "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )
    return path
