"""Mix the guitar with the kitchen effects. Write stems only to local/."""

import subprocess
from fractions import Fraction

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sg
import soundfile as sf

from performance import DURATION, F, N, filt, hp, put, rms, sec, sw
from room import root


def grab(id):
    y = np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                "local/sources/" + id + ".mp3",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-f",
                "f32le",
                "-",
            ]
        ),
        "<f4",
    ).reshape(-1, 2)
    return y


def db(g):
    return 10.0 ** (g / 20)


def edit(id):
    raw = grab(id)
    mus = np.zeros((N, 2), "f4")

    def clip(start, end, anchor, origin, speed, g, fi=0.02, fo=0.06):
        speed = Fraction(speed).limit_denominator(2000)
        src = round((origin + (start - anchor) * speed) * F)
        n = round((end - start) * F)
        assert src >= 0
        count = round(n * speed) + 32
        a = sg.resample_poly(raw[src : src + count], speed.denominator, speed.numerator, axis=0)[:n]
        z = np.arange(len(a)) / F
        gain = sw(z, 0, fi) * sw(z, end - start, end - start - fo)
        put(mus, start, a * gain[:, None], db(g))

    t = sec(30)
    # Four picked-up bars. Let the guitar answer the sound of the grill.
    v = 15 / 14
    clip(0.0, 15.984, 0.008, 3.422, v, 1.06, 0.036, 0.095)
    clip(19.913, 27.022, 20.003, 20.557, 48 / 49, -1.48, 0.069, 0.047)
    clip(26.945, 30.0, 27.003, 129.427, 48 / 49, -3.314, 0.041, 0.483)
    auto = [
        (0, 1.15),
        (2.8, 1.11),
        (3.2, 0.2),
        (3.8, -0.36),
        (5.41, -0.65),
        (5.779, -2.0),
        (6.688, -0.11),
        (7.3, 0.43),
        (9.92, 0.48),
        (11.41, -0.28),
        (12.8, -0.42),
        (13.84, -1.052),
        (15.25, -0.84),
        (15.93, -2.4),
        (19.8, 0.13),
        (20, 0.3),
        (21.5, -0.43),
        (22.73, -0.17),
        (24, 0.37),
        (25.7, 0.34),
        (26.94, 0.014),
        (27.2, -0.5),
        (28.75, -1.21),
        (29.5, -3.3),
        (30, -8.0),
    ]
    mus = hp(mus, 29.0)
    # Give the natural ambience space around the 2-5 kHz transients.
    mus = mus - 0.069 * filt(mus, (1900, 5240)) + 0.042 * filt(mus, (67, 142))
    m = np.interp(t, *zip(*auto))
    for at, attack, restore, db0 in [
        (1.25, 0.14, 0.114, 1.3),
        (2.997, 0.178, 0.235, 1.77),
        (3.75, 0.103, 0.232, 1.8),
        (5.75, 0.168, 0.48, 1.76),
        (7.0, 0.125, 0.174, 1.446),
        (9.994, 0.147, 0.15, 1.226),
        (12.98, 0.148, 0.314, 1.89),
        (14.875, 0.123, 0.149, 1.56),
        (21.201, 0.534, 0.52, 1.36),
        (26.998, 0.16, 0.18, 1.31),
    ]:
        m = m - db0 * sw(t, at - attack, at - 0.023) * sw(t, at + restore, at + 0.019)
    mus *= db(m[:, None])
    print(
        id,
        "sections rms",
        np.round([20 * np.log10(rms(mus[i * F : (i + 1) * F])) for i in range(30)], 2),
        flush=True,
    )
    return mus


def mixdown(id):
    t = sec(30.0)
    music = edit(id)
    ambience, sr = sf.read(root / "kitchen.wav")
    assert sr == F and len(ambience) == N
    assert np.max(np.abs(music[16 * F : int(19.9 * F)])) < 0.002
    mult = 3.31
    music *= mult
    effectgain = np.interp(
        t,
        [
            0,
            1.24,
            3.0,
            4.25,
            5.51,
            5.894,
            7.0,
            7.709,
            8.76,
            9.95,
            11.09,
            12.88,
            13.45,
            15.64,
            16.0,
            17.48,
            18.69,
            19.893,
            20.25,
            21.77,
            22.11,
            23.99,
            25.1,
            26.93,
            27.7,
            29.661,
            30.0,
        ],
        [
            1.96,
            1.64,
            1.57,
            1.37,
            1.32,
            1.81,
            1.59,
            1.42,
            1.19,
            1.17,
            1.16,
            1.44,
            1.51,
            1.39,
            1.57,
            1.613,
            1.68,
            1.51,
            1.41,
            1.41,
            1.33,
            1.334,
            1.29,
            1.33,
            1.273,
            1.64,
            1.38,
        ],
    )
    dry = hp(ambience * effectgain[:, None] + music, 21.0)

    def limit(a):
        power = ndi.uniform_filter1d(np.mean(a * a, axis=1), size=5973)
        rider = np.minimum(1.08, (0.251 / (np.sqrt(np.maximum(power, 0.0)) + 0.0008)) ** 0.224)
        rider = ndi.uniform_filter1d(rider, size=3431)[:, None]
        a *= rider
        # Stereo-linked, low distortion lookahead limiter, rounded knee
        pe = ndi.maximum_filter1d(np.abs(a).max(axis=1), size=1655)
        red = np.minimum(1.0, 0.741 / (pe + 0.00001))
        red = ndi.uniform_filter1d(red, size=1131)
        a *= red[:, None]
        fade = sw(t, 0.0, 0.009)[:, None] * sw(t, DURATION, DURATION - 0.22)[:, None]
        a *= fade
        return a, rider * red[:, None] * fade

    g = 1.0
    for n in range(5):
        gain = g
        test, envelope = limit(dry * gain)
        sf.write(root / "mix.wav", test, F, subtype="PCM_24")
        log = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-v",
                "info",
                "-i",
                str(root / "mix.wav"),
                "-af",
                "ebur128=peak=true",
                "-f",
                "null",
                "-",
            ],
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        ).stderr.rsplit("Summary:", 1)[1]
        LU = float(log.split("I:")[1].split()[0])
        print(
            id, n, "LUFS", LU, "TP", log.split("Peak:")[1].split()[0], "multiplier", round(g, 3), flush=True
        )
        if abs(LU + 13.4) < 0.15:
            break
        g *= db((-13.4 - LU) * 1.22)

    # Use the same stereo-linked gain on both buses and preserve PCM quantization.
    master, _ = sf.read(root / "mix.wav")
    score = hp(music, 21.0) * gain * envelope
    sf.write(root / "music.wav", score, F, subtype="FLOAT")
    sf.write(root / "foley.wav", master - score, F, subtype="FLOAT")


if __name__ == "__main__":
    mixdown("948")
