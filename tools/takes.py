"""Build the two optional graphic-free takes. Both are muted in the edit."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAKES = [("heat", 480, 624), ("chrome", 1152, 1308)]


def encode(name, start, stop, studio):
    frames = ROOT / "build/clean"
    dest = ROOT / ("local" if studio else "media") / ("clean-" + name + (".mov" if studio else ".mp4"))
    if dest.exists():
        raise FileExistsError(f"Move the existing take to a backup before rebuilding {dest.name}")
    for index in range(start, stop):
        frame = frames / f"f{index:04d}.jpg"
        if not frame.exists() or frame.stat().st_size < 12000:
            raise FileNotFoundError(frame)
    dest.parent.mkdir(parents=True, exist_ok=True)
    video_filter = "scale=1920:1080:flags=lanczos:in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,setsar=1"
    options = (
        [
            "-c:v",
            "prores_ks",
            "-profile:v",
            "3",
            "-pix_fmt",
            "yuv422p10le",
            # ProRes decoders also read the colour tags in each picture header.
            "-bsf:v",
            "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        ]
        if studio
        else [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-g",
            "24",
            "-maxrate",
            "13M",
            "-bufsize",
            "16M",
        ]
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-xerror",
            "-threads",
            "2",
            "-framerate",
            "48",
            "-start_number",
            str(start),
            "-i",
            str(frames / "f%04d.jpg"),
            "-frames:v",
            str(stop - start),
            "-filter_threads",
            "2",
            "-vf",
            video_filter,
            "-an",
            "-map_metadata",
            "-1",
            *options,
            "-threads:v",
            "3",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-video_track_timescale",
            "48000",
            "-movflags",
            "+faststart+write_colr" if studio else "+faststart",
            str(dest),
        ],
        check=True,
        cwd=ROOT,
    )
    print(dest.name, stop - start, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--studio", action="store_true", help="Write ProRes to local/ instead of public MP4 files"
    )
    parser.add_argument("--encode-only", action="store_true", help="Use frames already in build/clean")
    args = parser.parse_args()
    for name, start, stop in TAKES:
        if not args.encode_only:
            subprocess.run(
                [
                    sys.executable,
                    "src/render.py",
                    "--span",
                    str(start),
                    str(stop),
                    "--clean",
                    "-n",
                    "0",
                    "-w",
                    "2304",
                    "-d",
                    "build/clean",
                ],
                cwd=ROOT,
                check=True,
            )
        encode(name, start, stop, args.studio)
