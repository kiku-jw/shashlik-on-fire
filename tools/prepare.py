"""Decode licensed picture plates supplied by the editor. No network access."""

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "local/sources"
PLATES = [
    ("smoke", 4320605, 0, 280, 864),
    ("flame", 4109280, 0, 101, 1280),
    ("lick", 5596905, 0, 92, 1280),
    ("flare", 6698193, 0, 72, 1184),
    ("ash", 10229379, 41, 143, 1152),
    ("ember", 12605103, 0, 68, 1920),
]


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(group, allow_changes):
    problems = []
    with (ROOT / "assets/sources.tsv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            path = MEDIA / row["filename"]
            if group != "all" and (path.suffix == ".mp4") != (group == "picture"):
                continue
            if not path.is_file():
                problems.append(f"Missing {path.name} | {row['source']}")
            elif checksum(path) != row["sha256"]:
                msg = f"Different source: {path.name}"
                if allow_changes:
                    print(msg)
                else:
                    problems.append(msg)
    if problems:
        raise SystemExit("\n".join(problems) + "\nCheck local/sources against assets/sources.tsv.")
    print("Source check passed:", group, flush=True)


def plate(tag, asset, start, stop, width):
    import cv2 as cv

    cv.setNumThreads(1)
    dest = ROOT / "tmp" / tag
    dest.mkdir(parents=True, exist_ok=True)
    source = MEDIA / f"{asset}_hd.mp4"
    print("Decoding", tag, flush=True)
    cap = cv.VideoCapture(str(source), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    try:
        for frame in range(stop):
            if not cap.grab():
                raise OSError(f"{source.name} ended before frame {frame}")
            if frame < start:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise OSError(f"Cannot decode {source.name} frame {frame}")
            if image.shape[1] != width:
                image = cv.resize(image, (width, width * 9 // 16), interpolation=cv.INTER_AREA)
            if not cv.imwrite(
                str(dest / f"{frame}.jpg"), image, [cv.IMWRITE_JPEG_QUALITY, 97 if width > 1200 else 93]
            ):
                raise OSError(f"Cannot save {tag} frame {frame}")
    finally:
        cap.release()


def tongs():
    dest = ROOT / "tmp/steel"
    dest.mkdir(parents=True, exist_ok=True)
    print("Decoding tongs", flush=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(MEDIA / "steel.mp4"),
            "-map",
            "0:v:0",
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            "select='between(n,233,356)',format=yuvj444p",
            "-start_number",
            "233",
            "-fps_mode",
            "passthrough",
            "-threads:v",
            "2",
            "-q:v",
            "1",
            str(dest / "f%04d.jpg"),
        ],
        check=True,
    )
    if not all((dest / f"f{i:04}.jpg").is_file() for i in range(233, 357)):
        raise ValueError("Incomplete steel.mp4. Check source duration and rate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all", "picture", "audio"], default="picture")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--allow-changes", action="store_true", help="Use replacement media with the same timing"
    )
    args = parser.parse_args()
    verify(args.group, args.allow_changes)
    if not args.check_only and args.group != "audio":
        tongs()
        for item in PLATES:
            plate(*item)
        print("Plates ready in tmp/")
