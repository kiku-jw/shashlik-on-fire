"""Build the 48 fps Blender timeline from timeline.csv in the Video Editing template."""

import argparse
import csv
import os
import struct
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
TOTAL = 1440
FPS = 48


def fit_view(path, original_view, end):
    """Frame all strips in the saved layout when running Blender without a UI.

    In background mode the interactive View All operator has no drawing context.
    Only adjust the exact, unique factory View2D rectangles in an uncompressed file.
    Other layouts remain usable and can be framed manually with Home.
    """
    data = path.read_bytes()
    before = struct.pack("<8f", 1, 251, 1, 8, *original_view)
    after = struct.pack("<8f", 1, end + 1, 1, 8, -end * 0.023, end * 1.027, 0, 8.5)
    if data.count(before) == 1:
        data = data.replace(before, after)
    else:
        print("Use Home to fit the timeline if necessary.")
    # Do not publish workstation paths cached in the file selector or save header.
    for location in (path, path.parent, ROOT, Path.home()):
        raw = os.fsencode(location)
        if len(raw) < 5:
            continue
        while raw in data:
            start = data.index(raw)
            stop = data.index(b"\0", start)
            if (stop - start) > 1024:
                raise RuntimeError("Unexpected saved path")
            data = data[:start] + bytes(stop - start) + data[stop:]
    path.write_bytes(data)


def clips():
    with (ROOT / "timeline.csv").open(encoding="utf8", newline="") as source:
        for ordinal, row in enumerate(csv.DictReader(source), 1):
            start, stop = int(row["start"]), int(row["stop"])
            if not 0 <= start < stop <= TOTAL:
                raise ValueError(row)
            yield ordinal, row["label"], row["color"], start, stop


def build(studio, dest):
    if dest.exists():
        raise FileExistsError(f"Choose a new output to keep your edits safe: {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / ("local/master.mov" if studio else "media/picture.mp4")
    if not source.is_file():
        raise FileNotFoundError(source)

    def rel(path):
        return "//" + Path(os.path.relpath(path, dest.parent)).as_posix()

    area = next(
        a
        for a in bpy.context.screen.areas
        if a.type == "SEQUENCE_EDITOR" and a.spaces.active.view_type == "SEQUENCER"
    )
    view = next(r for r in area.regions if r.type == "WINDOW")
    x0, y0 = view.view2d.region_to_view(0, 0)
    x1, y1 = view.view2d.region_to_view(view.width - 1, view.height - 1)
    scene = bpy.context.scene
    scene.name = "Shashlik on Fire"
    scene.frame_start = 1
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    scene.render.use_sequencer = True
    scene.render.use_compositing = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.sequencer_colorspace_settings.name = "sRGB"
    scene.sync_mode = "AUDIO_SYNC" if studio else "FRAME_DROP"
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    ff = scene.render.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    ff.constant_rate_factor = "PERC_LOSSLESS"
    ff.ffmpeg_preset = "GOOD"
    ff.gopsize = 24
    ff.audio_codec = "AAC" if studio else "NONE"
    ff.audio_mixrate = 48000
    ff.audio_bitrate = 320
    ff.audio_channels = "STEREO"
    scene.render.filepath = "//Exports/Shashlik-"
    ed = scene.sequence_editor_create()
    ed.use_prefetch = True
    for channel, name in enumerate(
        ["Music", "Foley", "Reference", "Picture A", "Picture B", "No ribbons", "No chrome"], 1
    ):
        ed.channels[channel].name = name
    options = [(6, "heat", 480, 624), (7, "chrome", 1152, 1308)]
    for lane, *_ in options:
        ed.channels[lane].mute = True
    at = 1
    for i, label, color, start, stop in clips():
        lane = 4 + ((i - 1) % 2)
        strip = ed.strips.new_movie(f"{i:02d}  {label}", str(source), lane, at - start)
        if strip.content_duration != TOTAL:
            raise ValueError(f"Expected {TOTAL} frames, got {strip.content_duration}")
        strip.filepath = rel(source)
        strip.left_handle_offset = start
        strip.right_handle_offset = TOTAL - stop
        strip.channel = lane
        strip.color_tag = color
        strip.select = False
        assert (strip.left_handle, strip.right_handle) == (at, at + stop - start)
        scene.timeline_markers.new(f"{i:02d} {label}", frame=at)
        # Attach the correct source range to each cut, even after reordering the CSV.
        for track, take, first, last in options:
            begin, end = max(start, first), min(stop, last)
            if begin >= end:
                continue
            asset = (
                ROOT / ("local" if studio else "media") / ("clean-" + take + (".mov" if studio else ".mp4"))
            )
            if not asset.is_file():
                raise FileNotFoundError(asset)
            alt = ed.strips.new_movie(f"Clean {i:02d}  {label}", str(asset), track, at + first - start)
            assert alt.content_duration == last - first
            alt.filepath = rel(asset)
            alt.left_handle_offset = begin - first
            alt.right_handle_offset = last - end
            alt.channel = track
            alt.color_tag = "COLOR_08"
            alt.select = False
            assert (alt.left_handle, alt.right_handle) == (at + begin - start, at + end - start)
        at += stop - start
    scene.frame_end = at - 1
    if studio:
        for i, stem, name in [
            (1, "music", "Music"),
            (2, "foley", "Grill + Foley"),
            (3, "master", "Reference mix | muted"),
        ]:
            path = ROOT / "local" / (stem + ".wav")
            if not path.is_file():
                raise FileNotFoundError(path)
            strip = ed.strips.new_sound(name, str(path), i, 1)
            strip.sound.filepath = rel(path)
            strip.show_waveform = True
            strip.mute = i == 3
            strip.select = False
            strip.color_tag = ("COLOR_06", "COLOR_04", "COLOR_09")[i - 1]
    ed.active_strip = next(s for s in ed.strips if s.type == "MOVIE")
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(
        filepath=str(dest), relative_remap=False, compress=False, check_existing=False
    )
    if studio:
        # Sound strips store a separate directory as well as the audio datablock.
        bpy.ops.file.make_paths_relative()
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(
            filepath=str(dest), relative_remap=False, compress=False, check_existing=False
        )
    fit_view(dest, (x0, x1, y0, y1), scene.frame_end)
    print("SAVED", dest.name, scene.frame_end, "frames", len(ed.strips), "strips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--studio", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    default = "local/Shashlik-Studio.blend" if args.studio else "Shashlik.blend"
    build(args.studio, (args.output or ROOT / default).resolve())
