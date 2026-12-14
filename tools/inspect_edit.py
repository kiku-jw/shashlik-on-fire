"""Run in Blender background mode. No file is saved back to the input project."""

import csv
import sys
from pathlib import Path

import bpy

root = Path(__file__).resolve().parents[1]
args = sys.argv[sys.argv.index("--") + 1 :]
folder = Path(args[0])
studio = "--studio" in args
scene = bpy.context.scene
ed = scene.sequence_editor
assert scene.render.fps == 48 and scene.render.fps_base == 1.0
assert (scene.render.resolution_x, scene.render.resolution_y) == (1920, 1080)
assert (scene.frame_start, scene.frame_end) == (1, 1440)
assert scene.view_settings.view_transform == "Standard"
assert scene.render.ffmpeg.codec == "H264"
assert not bpy.data.texts and not bpy.data.libraries
assert not any(x.animation_data and x.animation_data.drivers for x in bpy.data.scenes)
paths = set(bpy.utils.blend_paths(absolute=False))
expected = (
    {"//master.mov", "//master.wav", "//music.wav", "//foley.wav"} if studio else {"//media/picture.mp4"}
)
for effect in ("heat", "chrome"):
    expected.add(f"//clean-{effect}.mov" if studio else f"//media/clean-{effect}.mp4")
assert paths == expected, paths
assert all(Path(bpy.path.abspath(path)).is_file() for path in paths)
movie = sorted(
    (m for m in ed.strips if m.type == "MOVIE" and m.channel in (4, 5)), key=lambda x: x.left_handle
)
options = sorted((m for m in ed.strips if m.channel in (6, 7)), key=lambda x: x.left_handle)
assert all(ed.channels[x].mute for x in (6, 7))
assert all(not ed.channels[x].mute for x in (4, 5))
assert [(int(m.left_handle), int(m.right_handle), m.channel) for m in options] == [
    (481, 625, 6),
    (1153, 1297, 7),
    (1297, 1309, 7),
]
assert len(ed.strips) == 16 + (3 if studio else 0)
audio = sorted((m for m in ed.strips if m.type == "SOUND"), key=lambda x: x.channel)
assert len(audio) == (3 if studio else 0)
if studio:
    assert [m.mute for m in audio] == [False, False, True]
    assert all(m.left_handle == 1 and m.right_handle == 1441 for m in audio)
    assert scene.render.ffmpeg.audio_codec == "AAC"
with (root / "timeline.csv").open(encoding="utf-8") as file:
    cuts = list(csv.DictReader(file))
assert len(movie) == len(cuts) == len(scene.timeline_markers)
at = 1
for i, (strip, row) in enumerate(zip(movie, cuts)):
    start, stop = int(row["start"]), int(row["stop"])
    assert strip.name.endswith(row["label"])
    assert strip.channel == 4 + i % 2 and not strip.mute
    assert strip.content_duration == 1440
    assert strip.left_handle_offset == start and strip.right_handle_offset == 1440 - stop
    assert (strip.left_handle, strip.right_handle) == (at, at + stop - start)
    assert any(m.frame == at and m.name.endswith(row["label"]) for m in scene.timeline_markers)
    at += stop - start
assert at == 1441
area = next(
    a
    for a in bpy.context.screen.areas
    if a.type == "SEQUENCE_EDITOR" and a.spaces.active.view_type == "SEQUENCER"
)
region = next(r for r in area.regions if r.type == "WINDOW")
print(
    "View",
    region.view2d.region_to_view(0, 0),
    region.view2d.region_to_view(region.width - 1, region.height - 1),
    flush=True,
)
scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "8"
scene.render.resolution_percentage = 25
ed.use_prefetch = False


def still(frame, name):
    scene.frame_set(frame)
    scene.render.filepath = str(folder / (name + ".png"))
    assert bpy.ops.render.render(write_still=True) == {"FINISHED"}


if "--samples" in args:
    for f in (1, 539, 960, 961, 1015, 1016, 1086, 1153, 1360, 1440):
        still(f, str(f))
    # Compare the graphic-free options with the base shots at the same frame.
    for lane, frame in [(6, 539), (7, 1217), (7, 1298)]:
        still(frame, "base" + str(frame))
        ed.channels[lane].mute = False
        still(frame, "clean" + str(frame))
        ed.channels[lane].mute = True
    # Move a clip in memory. Source 1015 must now replace source 0 at frame 1.
    clip = movie[10]
    clip.channel = 8
    clip.content_start -= clip.left_handle - 1
    assert clip.left_handle == 1
    still(1, "moved")
    if studio:
        result = bpy.ops.sound.mixdown(
            filepath=str(folder / "stereo.wav"),
            container="WAV",
            codec="PCM",
            format="F32",
            split_channels=False,
        )
        assert result == {"FINISHED"}
print(
    "PASS", len(movie), "cuts, 2 optional effects,", len(audio), "sound strips,", scene.frame_end, "frames"
)
