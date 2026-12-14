"""Render a shot or selected zero-based frames of the 30-second edit."""

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from butcher import carving
from dinner import dinner
from finish import finale
from fire import arrival, bed, dripping, flame_lines, handoff, shared_wipes, sparkopen
from fx import finalize
from glcore import COPY, Engine
from lens import liquidfilm
from season import seasoning
from steel import steel

ROOT = Path(__file__).resolve().parents[1]
CUTS = (60, 144, 216, 336, 480, 624, 714, 768, 960, 1015, 1152, 1296)
CAMERAS = (
    (60, sparkopen),
    (144, bed),
    (216, arrival),
    (336, dripping),
    (480, handoff),
    (624, flame_lines),
    (768, seasoning),
    (960, carving),
    (1015, steel),
    (1152, dinner),
    (1441, finale),
)


def stage(engine, frame):
    engine.target("a")
    engine.frame = frame
    for end, camera in CAMERAS:
        if frame < end:
            camera(engine, frame)
            break
    shared_wipes(engine, frame)
    if 945.0 < frame < 989.0:
        liquidfilm(engine, frame)


def quality(frame):
    """Production shutter sampling. Increase the budget near contacts and fast wipes."""
    if 948 <= frame < 1152:
        return next(
            n
            for stop, n in [(988, 6), (1009, 3), (1046, 9), (1117, 7), (1133, 5), (1152, 9)]
            if frame < stop
        )
    if 1132 <= frame < 1168 or 1284 <= frame < 1301:
        return 9
    if any(abs(frame - cut) < 10 for cut in CUTS):
        return 7
    if any(
        a <= frame <= b
        for a, b in [
            (159, 186),
            (272, 285),
            (349, 412),
            (574, 612),
            (698, 783),
            (828, 876),
            (962, 1121),
            (1167, 1298),
        ]
    ):
        return 6
    return 3 if frame < 129 or frame >= 1303 else 4


def render(engine, frame, samples):
    """Integrate shutter time, subpixel displacement and lens samples."""
    engine.shutter = samples
    engine.pupil = (0.0, 0.0)
    engine.jitter = (0.0, 0.0)
    if samples == 1:
        stage(engine, float(frame))
        source = engine.cur
    else:
        insert = 948 <= frame < 1152
        width = (0.578 if frame < 1052 else 0.478) if insert else 0.57
        spread = 0.88 if insert else 0.93
        cycle = (
            [0, 1, 1, 2, 3, 2, 5, 4, 3, 4, 7, 7, 7, 7, 5, 7, 7]
            if insert
            else [1, 1, 1, 2, 3, 3, 5, 3, 5, 5, 7, 7, 7, 5, 5, 7, 9]
        )[samples]
        engine.target("acc")
        for i in range(samples):
            dt = (i + 0.5) / samples - 0.5
            t = frame + dt * width
            if frame == 0 or frame in CUTS:
                t = max(frame, t)
            engine.jitter = (dt * spread, (((i * cycle) % samples + 0.5) / samples - 0.5) * spread)
            if insert:
                a = 2 * np.pi * ((i * (3 if samples in (5, 7) else 4)) % samples) / samples + 0.21
                r = 0.722 if samples <= 5 else (0.259 if i == samples // 2 else 0.777)
                engine.pupil = (r * np.cos(a), r * np.sin(a))
            stage(engine, t)
            key = engine.cur
            engine.target("acc", False)
            engine.screen(COPY, [key], blend="add", gain=1.0 / samples)
        source = "acc"
    engine.jitter = (0.0, 0.0)
    engine.frame = frame
    finalize(engine, source, frame)
    return engine.read()


def main():
    os.chdir(ROOT)
    with open("timeline.csv", encoding="utf8") as file:
        shots = {row["id"]: (int(row["start"]), int(row["stop"])) for row in csv.DictReader(file)}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", nargs="*", type=int, help="Zero-based source frame numbers")
    p.add_argument("--shot", choices=shots)
    p.add_argument("-d", "--output", type=Path, default=Path("build/frames"))
    p.add_argument("-w", "--width", type=int, default=960)
    p.add_argument(
        "-n", "--samples", type=int, default=1, help="1 for previews, 0 for automatic production quality"
    )
    p.add_argument(
        "--no-plates",
        action="store_true",
        help="Preview CGI without external smoke, flames or stock footage",
    )
    p.add_argument(
        "--clean", action="store_true", help="Hide the heat ribbons and chrome including their lens wipe"
    )
    p.add_argument("--span", nargs=2, type=int, metavar=("IN", "OUT"), help="Source range, end exclusive")
    p.add_argument(
        "--movie", action="store_true", help="Make an MP4 of a contiguous shot in the output folder"
    )
    p.add_argument("--all", action="store_true", help="Render all 1440 frames")
    args = p.parse_args()
    if sum(map(bool, [args.frames, args.shot, args.span, args.all])) != 1:
        p.error("Choose frame numbers, --shot, --span or --all")
    if args.width % 16 or not (160 <= args.width <= 7680) or not 0 <= args.samples <= 16:
        p.error("Width must be a multiple of 16 between 160 and 7680. Samples must be 0 to 16.")
    frames = range(*shots[args.shot]) if args.shot else (args.frames or range(1440))
    if args.span:
        frames = range(*args.span)
    if not frames or min(frames) < 0 or max(frames) > 1439:
        p.error("Frames range from 0 to 1439")
    if args.movie and list(frames) != list(range(frames[0], frames[0] + len(frames))):
        p.error("--movie needs a contiguous set of frames")
    if args.no_plates and any(945 <= f < 1015 for f in frames):
        p.error(
            "The tongs and their reflection need steel.mp4. Choose another range or run tools/prepare.py."
        )
    if not args.no_plates and not (ROOT / "tmp/smoke/0.jpg").exists():
        p.error("Run tools/prepare.py or use --no-plates for a CGI preview.")
    args.output.mkdir(parents=True, exist_ok=True)
    Path("tmp").mkdir(exist_ok=True)
    engine = Engine(args.width, args.width * 9 // 16)
    engine.clean = args.clean
    if args.no_plates:
        black = engine.image(np.zeros((4, 4, 3), dtype="uint8"))
        engine.film = lambda *_: black
    start = time.perf_counter()
    for i, frame in enumerate(frames):
        path = args.output / f"f{frame:04d}.jpg"
        image = render(engine, frame, args.samples or quality(frame))
        temp = path.with_suffix(".tmp.jpg")
        if not cv.imwrite(
            str(temp),
            image[:, :, ::-1],
            [
                cv.IMWRITE_JPEG_QUALITY,
                98,
                cv.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
            ],
        ):
            raise IOError(temp)
        os.replace(temp, path)
        if i % 8 == 0 or i == len(frames) - 1:
            print(path, i + 1, "of", len(frames), round(time.perf_counter() - start, 2), "s", flush=True)
    if args.movie:
        dest = args.output / ((args.shot or "preview") + ".mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "48",
                "-start_number",
                str(frames[0]),
                "-i",
                str(args.output / "f%04d.jpg"),
                "-frames:v",
                str(len(frames)),
                "-filter_threads",
                "2",
                "-vf",
                "scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p",
                "-c:v",
                "libx264",
                "-threads:v",
                "4",
                "-crf",
                "16",
                "-g",
                "24",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
        print(dest)


if __name__ == "__main__":
    main()
