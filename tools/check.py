"""Verify a fresh clone in Blender and FFmpeg, including a non-persistent sample recut."""

import argparse
import json
import os
import shutil
import subprocess
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def output(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT)


def video(path, frames, studio=False, master=False):
    data = json.loads(output("ffprobe", "-v", "error", "-show_streams", "-of", "json", path))
    streams = data["streams"]
    assert len(streams) == (2 if master else 1), path.name
    v = streams[0]
    assert v["codec_name"] == ("prores" if studio else "h264")
    assert (v["width"], v["height"], v["avg_frame_rate"], int(v["nb_frames"])) == (
        1920,
        1080,
        "48/1",
        frames,
    )
    assert v["color_space"] == "bt709"
    assert abs(float(v["duration"]) - frames / 48) < 0.0001
    if master:
        assert streams[1]["codec_name"] == "pcm_s24le"
    if not studio:
        assert path.stat().st_size < 50 * 1024 * 1024
        # Confirm every frame decodes, including the final GOP.
        output(
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        )


def pixels(path, frame=0):
    seek = ["-ss", f"{frame / 48:.9f}"] if frame else []
    result = output(
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        *seek,
        "-i",
        path,
        "-frames:v",
        "1",
        "-filter_threads",
        "1",
        "-vf",
        "scale=240:135:flags=area",
        "-pix_fmt",
        "rgb24",
        "-threads:v",
        "1",
        "-f",
        "rawvideo",
        "-",
    )
    assert len(result) == 240 * 135 * 3
    return result


def difference(a, b):
    assert len(a) == len(b)
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def sound(path):
    samples = array("f")
    samples.frombytes(
        output(
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            path,
            "-t",
            "30",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-f",
            "f32le",
            "-",
        )
    )
    assert len(samples) == 1440000 * 2
    return samples


def check(studio):
    blender = (
        os.environ.get("BLENDER")
        or shutil.which("blender")
        or "/Applications/Blender.app/Contents/MacOS/Blender"
    )
    if not Path(blender).is_file():
        raise SystemExit("Set BLENDER to the Blender 5.1 executable.")
    folder = ROOT / ("local" if studio else "media")
    picture = folder / ("master.mov" if studio else "picture.mp4")
    blend = ROOT / ("local/Shashlik-Studio.blend" if studio else "Shashlik.blend")
    data = blend.read_bytes()
    assert data.startswith(b"BLENDER")
    assert all(
        item not in data
        for item in (b"/Users/", b"/Volumes/", b"/private/", b"/home/", b"/var/folders/", b":\\Users\\")
    )
    if not studio:
        assert all(ext not in data for ext in (b".mp3", b".wav", b".mov", b"//local/"))
    video(picture, 1440, studio, master=studio)
    options = {}
    for effect, count in [("heat", 144), ("chrome", 156)]:
        options[effect] = folder / ("clean-" + effect + (".mov" if studio else ".mp4"))
        video(options[effect], count, studio)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        report = output(
            blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            "3",
            blend,
            "--python-exit-code",
            "1",
            "--python",
            ROOT / "tools/inspect_edit.py",
            "--",
            tmp,
            "--samples",
            *(["--studio"] if studio else []),
        ).decode()
        print(next(line for line in report.splitlines() if line.startswith("PASS ")), flush=True)
        errors = []
        for frame in [1, 539, 960, 961, 1015, 1016, 1086, 1153, 1360, 1440]:
            ref = pixels(picture, frame - 1)
            test = pixels(path / f"{frame}.png")
            errors.append(difference(ref, test))
        assert max(errors) < 7, errors
        assert pixels(path / "moved.png") == pixels(path / "1016.png")
        for effect, start, frame in [("heat", 480, 539), ("chrome", 1152, 1217), ("chrome", 1152, 1298)]:
            with_effect = pixels(path / f"base{frame}.png")
            without = pixels(path / f"clean{frame}.png")
            ref = pixels(options[effect], frame - 1 - start)
            error = difference(without, ref)
            assert error < 7, (effect, frame, error)
            assert difference(with_effect, without) > 0.12, (effect, frame, "invisible switch")
            assert error < difference(with_effect, ref), (effect, frame, "incorrect take")
        print(
            f"PASS 10 picture samples, max mean RGB error {max(errors):.2f}/255. Reordered shot matched. Both switches work."
        )
        if studio:
            expected = sound(folder / "master.wav")
            result = sound(path / "stereo.wav")
            peak = max(abs(x - y) for x, y in zip(expected, result))
            assert peak < 1e-6, peak
            print(f"PASS 30 s stereo mix. Peak difference {peak:.2e}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", action="store_true")
    check(parser.parse_args().studio)
