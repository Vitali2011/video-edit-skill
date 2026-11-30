#!/usr/bin/env python3
"""ve.py on synthetic clips: captions and faces, the spoken line's level, a full render and the check of the finished file,
intake, finish and the final folder — no network, nothing paid. The assembler's own tests live here too: the helpers
below used to be rows of `ve check` (the picture is the pieces of the spec, a piece's sound stays under its picture, a
caption holds until the next one).

  cd skills/video-edit/scripts && python3 -m pytest test_ve.py -q
Needs ffmpeg, numpy, scipy, Pillow, librosa (`ve beats`) and OpenCV (the TV reel's finish). Apple Vision is not needed:
the face detector is replaced by a stand-in, so every test runs on Linux too.
"""
import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ve

SR = 48000
NO_FACES = None


def setUpModule():
    global NO_FACES
    NO_FACES = mock.patch.object(ve, "face_boxes", lambda paths: [[] for _ in paths])
    NO_FACES.start()


def tearDownModule():
    NO_FACES.stop()
    ve._FACES.clear()


@contextlib.contextmanager
def faces(of):
    """The face detector replaced by `of(i)` → the faces of the i-th sampled frame (frame i is video second i × 0.5), or
    by None: no detector."""
    ve._FACES.clear()
    with mock.patch.object(ve, "face_boxes", (lambda paths: [of(i) for i in range(len(paths))]) if of else lambda paths: None):
        yield
    ve._FACES.clear()


def reel_edit(prefix):
    """The edit/ folder of a fresh reel folder whose two hand-off files are empty: a spec written in it and stamped (below)
    stands on that hand-off, as `ve check` and `ve finish` want of every spec."""
    edit = os.path.join(tempfile.mkdtemp(prefix=prefix), "edit")
    os.makedirs(edit)
    for k in ("cd", "sv"):
        json.dump({}, open(os.path.join(edit, "..", f"handoff-{k}.json"), "w"))
    return edit


def stamp(s, edit):
    """The spec s with the mark of the hand-off beside its folder (`_handoff.sha256`), its own _handoff kept."""
    from pathlib import Path
    reel = Path(edit).parent
    cd, sv = (json.load(open(reel / f"handoff-{k}.json")) for k in ("cd", "sv"))
    return {**s, "_handoff": {"sha256": ve.handoff_sum(cd, sv, reel), **(s.get("_handoff") or {})}}


def wav(path, x, sr=SR):
    x = np.clip(x, -1, 1).astype(np.float32)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", str(path)],
                   input=x.tobytes(), check=True)


def song(seed, secs=20.0, bpm=None):
    """A stand-in for a song: band-limited noise of its own colour; with bpm — a kick on every beat on top."""
    rng = np.random.default_rng(seed)
    n = int(secs * SR)
    x = np.convolve(rng.standard_normal(n), np.hanning(8 + 40 * seed), "same")
    x = 0.2 * x / np.abs(x).max()
    if bpm:
        step = int(60 / bpm * SR)
        k = np.exp(-np.arange(int(0.08 * SR)) / (0.015 * SR)) * np.sin(2 * np.pi * 60 * np.arange(int(0.08 * SR)) / SR)
        for i in range(0, n - len(k), step):
            x[i:i + len(k)] += 0.8 * k
    return x


def pictured(path, x, secs):
    """The sound x under a moving test picture, as a take."""
    a = str(path) + ".wav"
    wav(a, x)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=480x854:rate=24:duration={secs}",
                    "-i", a, "-shortest", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)


def take(path, secs=6.0, clicks=(2.0,), noise=0.003):
    """A take: a moving test picture, a room of `noise` level and sharp knob clicks at `clicks`."""
    rng = np.random.default_rng(99)
    x = noise * rng.standard_normal(int(secs * SR))
    for c in clicks:
        i = int(c * SR)
        k = int(0.008 * SR)  # an 8-ms click
        x[i:i + k] += 0.6 * rng.standard_normal(k) * np.exp(-np.arange(k) / (0.002 * SR))
    pictured(path, x, secs)


def room_take(path, secs=6.0, shouts=((2.0, 2.6), (4.0, 4.6)), moves=((3.0, 3.6),), shout=0.2, move=0.09):
    """A room take: quiet room, a child's shouts and the rustle of his moves (noise bursts of their own level, never
    clipped: a clipped burst stood in for a shout the limiter had already squashed)."""
    rng = np.random.default_rng(5)
    x = 0.003 * rng.standard_normal(int(secs * SR))
    for (a, b), amp in [(w, shout) for w in shouts] + [(w, move) for w in moves]:
        i, j = int(a * SR), int(b * SR)
        x[i:j] += amp * rng.standard_normal(j - i) * np.hanning(j - i)
    pictured(path, x, secs)


def band_noise(seed, secs, level, band=None):
    """Noise of rms `level`, inside `band` (lo, hi Hz) when given."""
    from scipy.signal import butter, sosfiltfilt
    x = np.random.default_rng(seed).standard_normal(int(secs * SR))
    if band:
        x = sosfiltfilt(butter(4, [band[0] / (SR / 2), band[1] / (SR / 2)], "band", output="sos"), x)
    return level * x / np.sqrt(np.mean(x ** 2))


def said_take(path, level, band=(1000, 3000), secs=4.0, said=(1.0, 1.6)):
    """A take with one spoken line in a quiet room: a burst of noise of rms `level`, in the speech band unless told."""
    x = band_noise(8, secs, 0.001)
    x[int(said[0] * SR):int(said[1] * SR)] += band_noise(9, said[1] - said[0], level, band)
    pictured(path, x, secs)


def screen_sound(secs=8.0):
    """The cartoon on the TV: speech-like noise, its syllables at 4 Hz."""
    rng = np.random.default_rng(7)
    t = np.arange(int(secs * SR)) / SR
    return 0.012 * np.convolve(rng.standard_normal(len(t)), np.hanning(12), "same") * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))


def run_ve(*args):
    out = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out):
        try:
            ve.main(list(args))
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, out.getvalue()


def quiet(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


# ---------------------------------------------------------------- the assembler's own tests, once rows of `ve check`

LAG_WARN = 0.02                          # s: a sound placed further than this from its place
GRAIN_SEEN = 1.0                         # of 255, luma spread on a flat take: the look's grain left by the encode (measured 1.6)
PICTURE_OTHER = 25                       # of 255, mean over the frame: no frame of the take this near = we cannot judge it
PICTURE_TIE = 0.5, 0.1                   # of 255 and a share of its distance: the frame due this close to the nearest = a tie
CAPTION_SEEN = 30.0                      # mean difference (of 255) from a caption's solid pixels above which it is not on
                                         # the frame: drawn 2.5–13, bare 46–172


def transients(x, hp=3500.0, top=8, min_gap=0.3, prom_pct=99):
    """Short sound events: high-pass, 5 ms RMS envelope, rise against the local median. [(t, dB above floor)]."""
    from scipy.signal import find_peaks
    y = ve.highpass(x, hp) if hp else x
    hop = int(0.005 * ve.SR)
    n = len(y) // hop
    env = np.array([ve.rms(y[i * hop:(i + 1) * hop]) for i in range(n)])
    floor = np.median(env) + 1e-9
    rise = np.maximum(0, np.diff(env, prepend=env[0]))
    peaks, props = find_peaks(rise, distance=max(1, int(min_gap / 0.005)), prominence=np.percentile(rise, prom_pct) or 1e-9)
    order = np.argsort(props["prominences"])[::-1][:top]
    return sorted((round(peaks[i] * 0.005, 3), round(ve.db(env[peaks[i]:peaks[i] + 3].max() / floor), 1)) for i in order)


def best_lag(mix, x, off, a, b, span=0.25):
    """Lag (s) that best lines the sound x up with the mix inside [a, b) of the timeline, by FFT cross-correlation."""
    seg = mix[int(a * ve.SR):int(b * ve.SR)]
    st = int(round((a + off - span) * ve.SR))
    ref = x[max(0, st):max(0, st) + len(seg) + int(2 * span * ve.SR)]
    if len(seg) < ve.SR // 4 or len(ref) <= len(seg):
        return 0.0, 0.0
    n = 1 << (len(ref) + len(seg)).bit_length()
    c = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(seg, n)), n)[:len(ref) - len(seg) + 1]
    energy = np.sqrt(np.convolve(ref ** 2, np.ones(len(seg)), "valid")) * (np.linalg.norm(seg) + 1e-9) + 1e-9
    c = c / energy[:len(c)]
    k = int(np.argmax(c))
    return (max(0, st) + k) / ve.SR - (a + off), float(c[k])


def grey_frames(path, spec, W, H):
    """Every frame of a file on the video's frame grid, cropped like the render and shrunk to 36×64 grey."""
    vf = f"fps={spec['fps']},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},scale=36:64:flags=area,format=gray"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 64, 36).astype(np.int16)


def picture_matches(rep, video, spec):
    """Each piece's first and last frame in the file against the whole take: the nearest frame of the take has to be the one
    due. No absolute distance can say this: a still shot looks alike at any moment, and a caption or a plate takes a right
    frame far from its take."""
    fps = spec["fps"]
    W, H = spec["size"]
    out, takes, pos, bad, odd, tied, sure = grey_frames(video, spec, W, H), {}, 0, [], [], 0, 0
    for i, piece in enumerate(spec["picture"], 1):
        src = takes.setdefault(piece["take"], grey_frames(piece["take"], spec, W, H))
        first = round(piece["from"] * fps)
        frames = round(piece["to"] * fps) - first         # what the render takes
        for name, k, due in (("first", pos, first), ("last", pos + frames - 1, first + frames - 1)):
            if k >= round(spec["end"] * fps):
                continue
            if k >= len(out) or due >= len(src):
                bad.append(f"piece {i}: its {name} frame is missing from the file")
                continue
            gaps = np.abs(src - out[k]).mean(axis=(1, 2))
            near = int(gaps.argmin())
            if gaps[near] > PICTURE_OTHER:
                odd.append(f"piece {i}: its {name} frame looks like no frame of its take")
            elif abs(near - due) <= 2:
                sure += 1
            elif gaps[due] - gaps[near] > max(PICTURE_TIE[0], PICTURE_TIE[1] * gaps[due]):
                bad.append(f"piece {i}: its {name} frame is {near - due:+d} frames off the take")
            else:
                tied += 1
        pos += frames
    name = "picture is the pieces of the spec"
    if bad:
        rep.add("FAIL", name, "; ".join(bad[:4]))
    elif odd:
        rep.add("WARN", name, "; ".join(odd[:3]) + " — a plate, a screen insert or another take")
    elif not sure:
        rep.add("SKIP", name, "a still shot, any moment of the take looks the same")
    else:
        rep.add("PASS", name, f"{sure} frames at the edges of {len(spec['picture'])} pieces are the frames due")


def cuts_on_the_plan(rep, spec):
    """Cuts land on whole frames: a gap to the sum of seconds, which the length alone would not show, is said here."""
    worst = max(ve.laid_out(spec), key=lambda p: abs(p["cut"] - p["plan"]), default=None)
    if worst and abs(worst["cut"] - worst["plan"]) >= 1 / spec["fps"] - 1e-9:
        rep.add("WARN", "cuts on the plan", f"worst at {worst['cut']:.2f} s, {(worst['cut'] - worst['plan']) * 1000:+.0f} ms from "
                "the sum of seconds")


def take_sound_placed(rep, mix, spec):
    """The takes' own sound found in the file, piece by piece: with the picture matched, this is lip sync. A shift is a WARN:
    under a song a piece of a second or so gives a chance peak."""
    name = "sound of the takes with the picture"
    if spec["take_gain_db"] <= -60:
        rep.add("SKIP", name, "the takes are muted in this spec")
        return
    lags, unseen = [], 0
    for piece in ve.laid_out(spec):
        d, pos = piece["to"] - piece["from"], piece["sound"]
        lag, corr = best_lag(mix, ve.pcm(piece["take"]), piece["from"] - pos, pos + 0.1, min(pos + d, spec["end"]) - 0.1) \
            if d >= 0.8 else (0.0, 0.0)
        if corr > 0.1:
            lags.append(lag)
        else:
            unseen += 1
    if not lags:
        rep.add("SKIP", name, "not found within 0.25 s of its place")
        return
    worst = max(lags, key=abs)
    rep.add("PASS" if abs(worst) <= LAG_WARN else "WARN", name,
            f"worst {worst * 1000:+.0f} ms over {len(lags)} pieces" + (f", {unseen} not found in the mix" if unseen else ""))


def sounds_placed(rep, mix, spec):
    """Each of `sounds` found in the file at its place, by its loudest 0.4 s. Under a song a sound may hide on a right file:
    named, not failed. A shift is a WARN: a steady tone correlates with itself every period. Only a sound missing from a
    mix with no song fails."""
    for s in spec["sounds"]:
        name, st = f"sound {os.path.basename(s['file'])} at {s['at']:.2f} s", s.get("from", 0)
        raw = ve.pcm(s["file"], st, (s["to"] - st) if s.get("to") else None)
        d = min(len(raw) / ve.SR, spec["end"] - s["at"])
        w, n = min(0.4, d), int(min(0.4, d) * ve.SR)
        c = np.cumsum(raw[:int(d * ve.SR)] ** 2)
        loud = int((c[n:] - c[:-n]).argmax()) / ve.SR if len(c) > n else 0.0
        lag, corr = best_lag(mix, np.pad(raw, (ve.SR, ve.SR)), 1.0 - s["at"], s["at"] + loud, s["at"] + loud + w)
        if corr <= 0.1 and spec["songs"]:
            rep.add("SKIP", name, "not found under the song")
            continue
        rep.add("FAIL" if corr <= 0.1 else "PASS" if abs(lag) <= LAG_WARN else "WARN", name,
                f"found {lag * 1000:+.0f} ms from its place" if corr > 0.1 else "not found in the file")


def bare_frames(video, spec):
    """Frames of the file at the edges of the caption windows (a frame is lost only there) that show none of the captions
    due on them. A picture the colour of the letters hides a lost frame: one-sided."""
    W, H = spec["size"]
    fps, end = spec["fps"], spec["end"]
    windows = ve.caption_windows(spec["captions"], end)
    layers = [np.asarray(img) for _, _, _, img in ve.measure_captions(spec, W, H)]
    last = int(round(end * fps)) - 1
    numbers = sorted({n for w in windows for t in w for n in (math.ceil(t * fps) - 1, math.ceil(t * fps)) if 0 <= n <= last})
    pick = "+".join(f"eq(n,{n})" for n in numbers)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{pick}'", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(len(numbers), H, W, 3)
    bare = []
    for n, frame in zip(numbers, frames):
        t = n / fps
        due = [px for px, (a, b) in zip(layers, windows) if a - 0.5 / fps <= t < b + 0.5 / fps]
        gaps = [float(np.abs(frame[px[..., 3] >= 230].astype(np.int16) - px[..., :3][px[..., 3] >= 230]).mean()) for px in due]
        if due and any(a <= t < b for a, b in windows) and min(gaps) > CAPTION_SEEN:
            bare.append(n)
    return bare


def rows_of(helper, *args):
    """The rows a helper adds, as the check would print them."""
    rep = ve.Report()
    quiet(helper, rep, *args)
    return "\n".join(f"{s:4s}  {w}: {d}" for s, w, d in rep.rows)


# ---------------------------------------------------------------- the TV of a room take

@unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg")
class SteadyScreen(unittest.TestCase):
    """A room take with a cartoon on its TV: the TV at one level, the boy level with it, his moves under it — and the check
    finds each fault in the file."""

    @classmethod
    def setUpClass(cls):
        cls.d = reel_edit("ve-steady-")
        room_take(os.path.join(cls.d, "room.mp4"))
        wav(os.path.join(cls.d, "tv.wav"), screen_sound())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.dirname(cls.d), True)

    def spec(self, name, **kw):
        s = {"size": [480, 854], "fps": 24, "end": 6.0, "out": name + ".mp4",
             "picture": [{"take": "room.mp4", "from": 0, "to": 6.0}],
             "sounds": [{"file": "tv.wav", "at": 0.0, "steady": True}],
             "lines": [{"text": "Look", "t": 2.0, "end": 2.6}, {"text": "Again", "t": 4.0, "end": 4.6}],
             "take_quiet": [{"t": 3.0, "end": 3.6, "gain_db": -24}],
             "captions": [{"t": 0.0, "end": 6.0, "text": "The TV stays.", "kind": "plate"}]}
        s.update(kw)
        p = os.path.join(self.d, name + ".json")
        json.dump(stamp(s, self.d), open(p, "w"))
        return p

    def rendered(self, name, **kw):
        spec = self.spec(name, **kw)
        code, out = run_ve("render", spec)
        self.assertEqual(code, 0, out)
        return spec, os.path.join(self.d, name + ".mp4"), out

    def altered(self, video, name, af):
        out = os.path.join(self.d, name + ".mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-af", af, "-c:v", "copy", out], check=True)
        return out

    def test_a_steady_screen_renders_at_one_level_and_the_lines_are_set_under_its_ceiling(self):
        spec, _, out = self.rendered("steady")
        self.assertIn("loudness: one constant gain", out)
        # the shouts stand ~12 dB over the TV in the take: the script lowers them to 3 dB under the ceiling, no knob
        self.assertRegex(out, r"line «Look»: gain -\d+\.\d dB — voice \+3\.0 dB against the steady sound's speech")
        code, out = run_ve("check", spec)
        self.assertIn("PASS  steady «tv.wav» holds one level", out)
        self.assertIn("PASS  «Look» level with «tv.wav»", out)
        self.assertIn("PASS  «Again» level with «tv.wav»", out)
        self.assertIn("PASS  the takes' moves under «tv.wav»", out)
        self.assertIn("PASS  loudness", out)

    def test_a_loud_take_over_a_quiet_screen_is_no_false_dip(self):
        # her laugh far over a quiet stretch of the cartoon leaked into the screen's estimate (−2.9…+2.3 dB false dips with
        # the screen-only fit); with the take as a second term the steady screen passes. Part of what is left is the AAC
        # encoder hiding the quiet screen under a loud shout: the shout stays moderate
        room_take(os.path.join(self.d, "laugh.mp4"), secs=20.0, shouts=[(a, a + 0.6) for a in (3, 6, 9, 12, 15)],
                  moves=(), shout=0.4)
        wav(os.path.join(self.d, "tv20b.wav"), screen_sound(22.0))
        spec, _, _ = self.rendered("steady-laugh", end=20.0, picture=[{"take": "laugh.mp4", "from": 0, "to": 20.0}],
                                   sounds=[{"file": "tv20b.wav", "at": 0.0, "steady": True}], lines=[], take_quiet=[],
                                   captions=[{"t": 0.0, "end": 20.0, "text": "The TV stays.", "kind": "plate"}])
        code, out = run_ve("check", spec)
        self.assertIn("PASS  steady «tv20b.wav» holds one level", out)

    def test_a_take_that_carries_the_screen_does_not_hide_a_doubled_screen(self):
        # a take whose own sound is the cartoon (a cut to it full-screen) under the steady cartoon: the screen plays doubled,
        # +6 dB, at 2–4 s — the two-term fit would put it in the take's term
        tv = screen_sound(8.0)
        x = 0.003 * np.random.default_rng(5).standard_normal(int(6.0 * SR))
        x[int(2.0 * SR):int(4.0 * SR)] += tv[int(2.0 * SR):int(4.0 * SR)]
        pictured(os.path.join(self.d, "same.mp4"), x, 6)
        spec, _, _ = self.rendered("steady-same", picture=[{"take": "same.mp4", "from": 0, "to": 6.0}], lines=[],
                                   take_quiet=[])
        code, out = run_ve("check", spec)
        # the doubled windows themselves, not a chance one
        self.assertRegex(out, r"FAIL  steady «tv\.wav» holds one level: \d+ of \d+ windows off, [^;]*\+[45]\.\d dB; 2\.0 s \+[45]")

    def test_a_move_between_close_lines_is_measured(self):
        # lines 0.7 s apart and a shout-level thump between them: it used to fall between the windows
        room_take(os.path.join(self.d, "close.mp4"), shouts=((2.0, 2.6), (3.3, 3.9)), moves=((2.62, 3.25),), move=0.2)
        spec, _, _ = self.rendered("steady-close", picture=[{"take": "close.mp4", "from": 0, "to": 6.0}], take_quiet=[],
                                   lines=[{"text": "Look", "t": 2.0, "end": 2.6}, {"text": "Again", "t": 3.3, "end": 3.9}])
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  the takes' moves under «tv.wav»", out)

    def test_a_steady_sound_that_stops_early_is_refused(self):
        for name, snd in [("steady-short", {"to": 3.0}), ("steady-past-file", {"file": "tv4.wav", "to": 6.0})]:
            # the second: `to` past the end of a 4-s file — the file decides, not the spec
            wav(os.path.join(self.d, "tv4.wav"), screen_sound(4.0))
            spec = self.spec(name, sounds=[{"file": "tv.wav", "at": 0.0, "steady": True, **snd}])
            with self.assertRaises(SystemExit) as e:
                ve.main(["render", spec])
            self.assertIn("would go silent", str(e.exception.code))

    def test_take_quiet_over_a_line_is_refused(self):
        # inside the line, and ending right on its start (its 80-ms ramp would lower the first word)
        for name, q in [("steady-overlap", {"t": 2.4, "end": 3.0}), ("steady-touch", {"t": 1.0, "end": 2.0})]:
            spec = self.spec(name, take_quiet=[{**q, "gain_db": -20}])
            with self.assertRaises(SystemExit) as e:
                ve.main(["render", spec])
            self.assertIn("overlaps the line", str(e.exception.code))

    def test_a_song_beside_the_screen_skips_the_take_rows(self):
        wav(os.path.join(self.d, "song.wav"), song(1))
        spec, _, _ = self.rendered("steady-song", songs=[{"file": "song.wav", "at": 0.0, "song_at": 0.0}])
        code, out = run_ve("check", spec)
        self.assertIn("SKIP  the takes' moves under «tv.wav»", out)
        self.assertIn("SKIP  «Look» level with «tv.wav»", out)

    def test_a_dip_of_the_screen_in_the_file_fails(self):
        spec, video, _ = self.rendered("steady-dip")
        code, out = run_ve("check", spec, "--video", self.altered(video, "dip", "volume=0.4:enable='between(t,2.0,3.0)'"))
        self.assertIn("FAIL  steady «tv.wav» holds one level", out)

    def test_a_compressor_on_the_mix_is_caught(self):
        # what the first assembly of a TV reel did: the mix compressed, the TV rides the shouts
        spec, video, _ = self.rendered("steady-comp")
        comp = self.altered(video, "comp", "acompressor=threshold=-40dB:ratio=10:attack=5:release=120:makeup=8")
        code, out = run_ve("check", spec, "--video", comp)
        self.assertIn("FAIL  steady «tv.wav» holds one level", out)

    def test_a_shout_over_the_screen_in_the_file_fails(self):
        # the boy 11 dB over the TV: the render never makes this, so everything but the first line is made 12 dB quieter
        spec, video, _ = self.rendered("steady-shout")
        self.assertIn("PASS  «Look» level with «tv.wav»", run_ve("check", spec)[1])
        code, out = run_ve("check", spec, "--video", self.altered(video, "shout", "volume=0.25:enable='lt(t,1.9)+gt(t,2.7)'"))
        self.assertIn("FAIL  «Look» level with «tv.wav»", out)

    def test_moves_over_the_screen_fail_until_take_quiet(self):
        spec, _, _ = self.rendered("steady-moves", take_quiet=[])
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  the takes' moves under «tv.wav»", out)

    def test_take_denoise_takes_the_hiss_out(self):
        # the room's hiss in 0.2–1.5 s, nobody speaking, no TV: denoise must make it at least 6 dB quieter
        def hiss(name, **kw):
            spec, video, _ = self.rendered(name, sounds=[], lines=[], take_quiet=[], **kw)
            x = ve.pcm(video)
            return ve.db(ve.rms(x[int(0.2 * ve.SR):int(1.5 * ve.SR)]))
        self.assertLess(hiss("hiss-denoised", take_denoise=True), hiss("hiss-raw") - 6)

    def test_the_tv_reel_finishes_in_stages_kept_out_of_the_final_folder(self):
        # a dark room with a pale blue glowing TV and a cartoon for it: the staged finish (screen_fit.py) still assembles,
        # its stages land in finish/ beside the spec, and the output folder holds the reel and its check alone
        # the room take is 1080×1920 with fine still grain: the 1080 stage is made from it, not from the 480p clean file
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x30261c:size=1080x1920:rate=24:duration=3",
                        "-i", os.path.join(self.d, "room.mp4.wav"), "-vf", "noise=alls=14:allf=u,"
                        "drawbox=x=270:y=450:w=540:h=315:color=0xcde1f5:t=fill", "-shortest", "-pix_fmt", "yuv420p", "-crf", "10",
                        "-c:a", "aac", os.path.join(self.d, "tvroom.mp4")], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=24:duration=6", "-i",
                        os.path.join(self.d, "tv.wav"), "-shortest", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        os.path.join(self.d, "cartoon.mp4")], check=True)
        spec = self.spec("tv-reel", end=3.0, picture=[{"take": "tvroom.mp4", "from": 0, "to": 3.0}], lines=[], take_quiet=[],
                         screen={"cartoon": "cartoon.mp4"}, sounds=[{"file": "cartoon.mp4", "at": 0, "steady": True}],
                         captions=[{"t": 0.0, "end": 3.0, "text": "The TV stays.", "kind": "plate", "y": 0.5}])
        out = os.path.join(self.d, "tv-final", "reel.mp4")
        code, log = run_ve("finish", spec, "--out", out)
        self.assertIn("PASS  file: h264 yuv420p 1080×1920", log)
        self.assertIn("PASS  the cartoon's sound on its picture", log)
        self.assertEqual(sorted(os.listdir(os.path.dirname(out))), ["reel.check.txt", "reel.mp4"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.d, "finish"))), ["1080.mp4", "clean.mp4", "tv.mp4"])
        frame = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", out, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
                                "rgb24", "-"], capture_output=True, check=True).stdout
        screen = np.frombuffer(frame, np.uint8).reshape(1920, 1080, 3)[500:700, 350:700]
        self.assertGreater(screen.std(), 40)   # the test card's bars, not the flat glow of the empty screen

        def wall(path, vf=None):   # the room's wall under the TV, one frame
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", path] + (["-vf", vf] if vf else []) +
                                 ["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
            return np.frombuffer(raw.stdout, np.uint8).reshape(1920, 1080)[1100:1800].astype(float)

        def psnr(a, b):
            return 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))
        room = os.path.join(self.d, "tvroom.mp4")
        made, own = wall(os.path.join(self.d, "finish", "1080.mp4")), wall(room)
        through = wall(room, "scale=480:854,hqdn3d=1.5:1.5:3:3,scale=1080:1920:flags=lanczos,unsharp=5:5:0.6:5:5:0.0")
        self.assertGreater(psnr(made, own), psnr(made, through) + 6)   # the take's grain, not its 480p copy's


# ---------------------------------------------------------------- captions, songs and the rows of the check

@unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg")
class Edit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = reel_edit("ve-test-")
        take(os.path.join(cls.d, "take.mp4"))
        wav(os.path.join(cls.d, "a.wav"), song(1))
        wav(os.path.join(cls.d, "b.wav"), song(3))
        wav(os.path.join(cls.d, "beat.wav"), song(2, bpm=120))
        json.dump([[0.1, 0.4, "la"]], open(os.path.join(cls.d, "words.json"), "w"))   # sung only before the reel's seconds

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.dirname(cls.d), True)

    def spec(self, name, **kw):
        s = {"size": [480, 854], "fps": 24, "end": 6.0, "out": name + ".mp4", "take_gain_db": 6,
             "picture": [{"take": "take.mp4", "from": 0, "to": 6.0}],
             "songs": [{"file": "a.wav", "at": 0.0, "song_at": 3.0, "words": "words.json"},
                       {"file": "b.wav", "at": 2.0, "song_at": 5.0, "words": "words.json"}],
             "captions": [{"t": 0.0, "end": 2.5, "text": "He has no idea.", "kind": "plate"},
                          {"t": 2.5, "end": 6.0, "text": "Then the knob.", "kind": "plate"}]}
        s.update(kw)
        p = os.path.join(self.d, name + ".json")
        json.dump(stamp(s, self.d), open(p, "w"))
        return p

    def render_check(self, spec):
        code, out = run_ve("render", spec)
        self.assertEqual(code, 0, out)
        return run_ve("check", spec)

    def test_a_clean_reel_is_ready_and_its_second_song_is_placed_exactly(self):
        code, out = self.render_check(self.spec("good"))
        self.assertEqual(code, 0, out)
        self.assertEqual(out.strip().splitlines()[-1], "READY")
        self.assertNotIn("SKIP", out)                # no row of the main road says «not measured»
        for row in ("file", "loudness", "sound from the first frame, no silence", "the song comes in on time and on sound",
                    "the end does not cut a sung word", "shots as the scenario plans", "caption «He has no idea.»", "a caption on screen all the time"):
            self.assertIn(f"PASS  {row}: ", out)
        mix, b = ve.pcm(os.path.join(self.d, "good.mp4")), ve.pcm(os.path.join(self.d, "b.wav"))
        lag, corr = best_lag(mix, b, 3.0, 2.2, 5.8)  # song b: second 5.0 at video 2.0; the overlap must not shift it
        self.assertGreater(corr, 0.5)
        self.assertLess(abs(lag), 0.02)

    def test_the_limiter_leaves_the_codec_its_lift(self):
        # limited at −1.5 dBTP, AAC lifted a line over level music to −0.9 — the file failed its own check
        self.assertLessEqual(ve.TRUE_PEAK + ve.AAC_LIFT, ve.PEAK_MAX)
        self.assertIn(f"limit={10 ** (ve.TRUE_PEAK / 20):.4f}", ve.track_limiter())

    def test_loudness_is_one_constant_gain(self):
        # half-second by half-second the finished sound stands one and the same gain over the mix before that gain: a
        # normaliser on the mix rode it by several dB inside the reel
        take(os.path.join(self.d, "calm.mp4"), clicks=())     # no click for the limiter to hold: the gain alone is measured
        spec = self.spec("one-gain", picture=[{"take": "calm.mp4", "from": 0, "to": 6.0}])
        code, out = run_ve("render", spec)
        self.assertRegex(out, r"loudness: one constant gain \+\d+\.\d\d dB on every track \(-1[34]\.\d LUFS\)")
        loaded = ve.load_spec(spec)
        pre = os.path.join(self.d, "pre.wav")
        ins = ve.take_inputs(loaded) + sum([["-i", s["file"]] for s in loaded["songs"]], [])
        subprocess.run(["ffmpeg", "-v", "error", "-y"] + ins + ["-filter_complex", ve.audio_graph(loaded, 1, 0.0), "-map",
                                                                "[mix]", "-ar", "48000", pre], check=True)
        a, b, w = ve.pcm(pre), ve.pcm(os.path.join(self.d, "one-gain.mp4")), ve.SR // 2
        gains = [ve.db(ve.rms(b[i:i + w])) - ve.db(ve.rms(a[i:i + w])) for i in range(0, 5 * ve.SR, w)]   # before the fade
        self.assertGreater(min(gains), 3)
        self.assertLess(max(gains) - min(gains), 0.3, gains)

    def test_a_removed_knob_is_refused_in_words(self):
        line = {"text": "Change it", "t": 4.0, "end": 4.6}
        for name, kw, words in (
                ("k-gain", {"lines": [{**line, "gain_db": 4}]}, "unknown key gain_db in lines"),
                ("k-mouth", {"lines": [{**line, "mouth": 4.0, "shift": 0.1}]}, "unknown keys mouth, shift in lines"),
                ("k-loud", {"loudness": -16}, "unknown key loudness in the spec"),
                ("k-peak", {"true_peak": -2.0}, "unknown key true_peak in the spec"),
                ("k-pocket", {"voice_pocket_db": 6}, "unknown key voice_pocket_db in the spec"),
                ("k-allow", {"allow": {"caption_gaps": "why"}, "events": []}, "unknown keys allow, events in the spec"),
                ("k-bpm", {"songs": [{"file": "a.wav", "at": 0, "song_at": 0, "bpm": 120, "on": "knob"}]},
                 "unknown keys bpm, on in songs")):
            with self.subTest(name), self.assertRaises(SystemExit) as e:
                ve.load_spec(self.spec(name, **kw))
            self.assertIn(words, str(e.exception.code))

    def test_a_line_over_a_song_without_words_fails(self):
        words = os.path.join(self.d, "a.words.json")
        with open(words, "w") as f:
            json.dump({"words_timestamps": [{"word": "Ray", "start_ms": 3100, "end_ms": 3400}]}, f)
        spec = self.spec("no-words", songs=[{"file": "a.wav", "at": 0.0, "song_at": 3.0, "words": "a.words.json"},
                                            {"file": "b.wav", "at": 2.0, "song_at": 5.0}],
                         lines=[{"text": "Change it", "t": 4.0, "end": 4.6}])
        code, out = self.render_check(spec)
        self.assertIn("FAIL  line «Change it» in the song's pause: a song playing there has no words file", out)
        self.assertIn("creative-director owes it", out)

    def test_a_line_over_a_sung_word_fails(self):
        with open(os.path.join(self.d, "sung.json"), "w") as f:
            json.dump([[7.1, 7.4, "Ray"]], f)        # song second 7.1 = video 4.1 s
        songs = [{"file": "a.wav", "at": 0.0, "song_at": 3.0, "words": "sung.json"}]
        code, out = self.render_check(self.spec("on-word", songs=songs, lines=[{"text": "Change it", "t": 4.0, "end": 4.6}]))
        self.assertIn("FAIL  line «Change it» in the song's pause: sung under it: Ray@4.1", out)
        code, out = run_ve("check", self.spec("off-word", songs=songs, out="on-word.mp4",
                                              lines=[{"text": "Change it", "t": 4.5, "end": 5.1}]))
        self.assertIn("PASS  line «Change it» in the song's pause", out)

    def test_takes_of_different_frame_size_render(self):
        big = os.path.join(self.d, "big.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=720x1280:rate=24:duration=3",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-shortest", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        big], check=True)
        spec = self.spec("sizes", picture=[{"take": "take.mp4", "from": 0, "to": 3.0}, {"take": "big.mp4", "from": 0, "to": 3.0}],
                         songs=[{"file": "a.wav", "at": 0.0, "song_at": 3.0}])
        code, out = run_ve("render", spec)
        self.assertEqual(code, 0, out)
        self.assertEqual(ve.frame_size(os.path.join(self.d, "sizes.mp4")), (480, 854))

    def test_an_empty_words_file_fails_the_rows_that_need_it(self):
        with open(os.path.join(self.d, "empty.words.json"), "w") as f:
            json.dump({"words_timestamps": []}, f)
        spec = self.spec("empty-words", songs=[{"file": "a.wav", "at": 0.0, "song_at": 3.0, "words": "empty.words.json"}],
                         lines=[{"text": "Change it", "t": 4.0, "end": 4.6}])
        code, out = self.render_check(spec)
        self.assertIn("FAIL  line «Change it» in the song's pause: a song playing there has no words file, or an empty", out)
        self.assertIn("FAIL  the end does not cut a sung word: a song playing there has no words file, or an empty", out)
        self.assertNotIn("SKIP", out)

    def test_a_reel_without_captions_fails(self):
        code, out = self.render_check(self.spec("no-captions", captions=[]))
        self.assertIn("FAIL  a caption on screen all the time: none at 0.00–6.00 s", out)

    def test_too_many_captions_or_one_too_fast_to_read_fail_the_same_row(self):
        cap = lambda t, end, text="He has no idea.": {"t": t, "end": end, "text": text, "kind": "karaoke", "y": 0.3 + t / 10}
        spec = self.spec("layers", captions=[cap(0, 6), cap(0.5, 6), cap(1.0, 6)])   # the sung line, a subtitle and a thought
        self.assertIn("FAIL  a caption on screen all the time: more than 2 at once at 1.0 s", self.render_check(spec)[1])
        spec = self.spec("fast", captions=[cap(0, 5.0), cap(5.0, 6.0, "Twenty-seven letters is fast")], out="layers.mp4")
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  a caption on screen all the time: too fast to read, over 20 chars/s: «Twenty-seven letters is » 28", out)
        ok = self.spec("readable", captions=[cap(0, 3.6), cap(3.6, 6.0, "Twenty-seven letters is fast")], out="layers.mp4")
        self.assertIn("PASS  a caption on screen all the time", run_ve("check", ok)[1])   # 12 chars/s, 4 words in 2.4 s

    def test_a_read_caption_holds_as_long_as_reading_it_aloud_plus_a_second(self):
        self.assertAlmostEqual(ve.read_aloud("I made Mom an apology song."), 6 * 60 / 183 + 1)   # 2.97 s
        self.assertAlmostEqual(ve.read_aloud("Proud of you|🥹"), 3 * 60 / 183 + 1)              # the emoji is not read
        cap = lambda t, end, text, kind: {"t": t, "end": end, "text": text, "kind": kind, "y": 0.2 + t / 10}
        spec = self.spec("short", captions=[cap(0, 2.5, "I made Mom an apology song.", "plate"),
                                            cap(2.5, 6.0, "Then the knob.", "plate")], out="short.mp4")
        code, out = self.render_check(spec)
        self.assertIn("FAIL  a caption on screen all the time: shorter than reading it aloud + 1 s: "
                      "«I made Mom an apology so» 2.5 s of 3.0 — a longer window", out)        # and only that one
        just = self.spec("just", captions=[cap(0, 2.97, "I made Mom an apology song.", "plate"),
                                           cap(2.97, 6.0, "Then the knob.", "plate")], out="short.mp4")
        self.assertIn("PASS  a caption on screen all the time", run_ve("check", just)[1])       # exactly long enough

    def test_song_words_and_the_spoken_line_leave_with_the_sound(self):
        cap = lambda t, end, text, kind: {"t": t, "end": end, "text": text, "kind": kind, "y": 0.2 + t / 10}
        self.render_check(self.spec("heard", out="heard.mp4"))              # its own file: the check reads only the spec
        for kind in ("karaoke", "line", "bare"):
            spec = self.spec(kind, captions=[cap(0, 1.2, "You say you don't need", kind),
                                             cap(1.2, 6.0, "a thing, my dear.", kind)], out="heard.mp4")
            self.assertIn("PASS  a caption on screen all the time", run_ve("check", spec)[1], kind)
        for kind in ("question", "thought"):
            spec = self.spec(kind, captions=[cap(0, 1.2, "Who gave up the most", kind),
                                             cap(1.2, 6.0, "a thing, my dear.", "karaoke")], out="heard.mp4")
            self.assertIn("shorter than reading it aloud + 1 s: «Who gave up the most» 1.2 s of 2.6",
                          run_ve("check", spec)[1], kind)

    def test_caption_holes(self):
        cap = lambda t, end: {"t": t, "end": end}
        self.assertEqual(ve.caption_holes([cap(0, 4.2), cap(4.2, 9.0), cap(23.6, 27.1)], 27.1), [(9.0, 23.6)])
        self.assertEqual(ve.caption_holes([cap(0.2, 3.0), cap(3.05, 6.0)], 6.0), [(0.0, 0.2)])   # a late hook is a hole
        self.assertEqual(ve.caption_holes([cap(0, 5.0), cap(1.0, 2.0), cap(5.0, 5.95)], 6.0), [])  # overlap, one frame short

    def test_caption_windows_close_what_a_frame_could_land_in(self):
        cap = lambda t, end: {"t": t, "end": end}
        self.assertEqual(ve.caption_windows([cap(0, 2.87), cap(2.88, 6.0)], 6.0), [(0.0, 2.88), (2.88, 6.0)])
        self.assertEqual(ve.caption_windows([cap(0.05, 3.0), cap(3.0, 5.95)], 6.0), [(0.0, 3.0), (3.0, 6.0)])  # head, tail
        self.assertEqual(ve.caption_windows([cap(0, 2.0), cap(3.0, 6.0)], 6.0), [(0.0, 2.0), (3.0, 6.0)])       # a real hole stays

    def test_a_caption_holds_until_the_next_one(self):
        # windows to 2.87 and from 2.88 once left frame 69 (2.875 s) without its plate
        spec = self.spec("seam", captions=[{"t": 0, "end": 2.87, "text": "First one.", "kind": "plate"},
                                           {"t": 2.88, "end": 6.0, "text": "Second one.", "kind": "plate"}])
        self.assertEqual(run_ve("render", spec)[0], 0)
        video, loaded = os.path.join(self.d, "seam.mp4"), ve.load_spec(spec)
        self.assertEqual(bare_frames(video, loaded), [])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", "select='between(n,68,70)'", "-vsync", "0", "-f",
                              "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(3, 854, 480)
        self.assertGreater(frames[:, 128:133, 225:255].mean(axis=(1, 2)).min(), 225)    # the light box on all three
        # and the helper does see a lost frame: frame 60 of the same reel taken from its clean picture
        clean, lost = os.path.join(self.d, "seam-clean.mp4"), os.path.join(self.d, "seam-lost.mp4")
        quiet(ve.render, loaded, clean, notext=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", clean, "-filter_complex",
                        "[0:v][1:v]overlay=enable='eq(n,69)'[v]", "-map", "[v]", "-map", "0:a", "-c:a", "copy", "-crf", "16",
                        "-pix_fmt", "yuv420p", lost], check=True)
        self.assertEqual(bare_frames(lost, loaded), [69])

    def test_a_caption_on_a_face_fails_and_names_the_seconds(self):
        spec = self.spec("on-face")                  # plates at y 0.16: their box is 0.15–0.22 of the height
        self.assertEqual(run_ve("render", spec)[0], 0)
        with faces(lambda i: [(0.4, 0.15, 0.6, 0.25)] if i in (3, 4) else []):       # a face there at 1.5 and 2.0 s
            code, out = run_ve("check", spec)
            self.assertEqual(code, 1, out)
            self.assertRegex(out, r"FAIL  caption «He has no idea\.»: .*; on a face at 1\.5, 2\.0 s — move it \(y, x\) or cut the text")
            self.assertIn("PASS  caption «Then the knob.»", out)
            self.assertIn("NOT READY — 1 FAIL", out)
        with faces(lambda i: [(0.4, 0.3, 0.6, 0.45), (0.0, 0.16, 0.05, 0.2)]):       # under the plates and beside them
            code, out = run_ve("check", spec)
            self.assertEqual(code, 0, out)
        with faces(None):                             # a gate that cannot be measured is not a pass
            code, out = run_ve("check", spec)
            self.assertEqual(code, 1, out)
            self.assertRegex(out, r"FAIL  caption «He has no idea\.»: .*no face detector — run with --with pyobjc-framework-Vision")

    def test_a_line_gain_ramps_instead_of_stepping(self):
        take(os.path.join(self.d, "room.mp4"), clicks=(), noise=0.02)
        spec = ve.load_spec(self.spec("ramp", picture=[{"take": "room.mp4", "from": 0, "to": 6.0}], songs=[], captions=[],
                                      lines=[{"text": "Change it", "t": 2.0, "end": 3.0}]))
        mixed = os.path.join(self.d, "ramp.wav")
        quiet(ve.mix_wav, spec, mixed, [{"gain_db": -12.0, "over_db": None}])
        x = ve.pcm(mixed)
        lv = [ve.db(ve.rms(x[i:i + ve.SR // 100])) for i in range(0, len(x) - ve.SR // 100, ve.SR // 100)]  # 10 ms
        outside, inside = np.mean(lv[50:150]), np.mean(lv[200:280])
        self.assertAlmostEqual(inside - outside, -12, delta=2)
        ramp = lv[185:190]                           # 1.85–1.90 s: the 50 ms before full gain at 1.9 s
        mid = [v for v in ramp if inside + 2 < v < outside - 2]
        self.assertGreaterEqual(len(mid), 3, ramp)   # a step lands in at most one 10-ms window; a ramp spans several
        self.assertTrue(all(b <= a + 1 for a, b in zip(ramp, ramp[1:])), ramp)  # and only goes down

    def test_beats_prints_the_bars_creative_director_cuts_by(self):
        code, out = run_ve("beats", os.path.join(self.d, "beat.wav"), "--bpm", "120")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"beat\.wav: 1\d\d\.\d BPM, \d+ beats")
        bars = [[float(v) for v in ln.split(":")[1].split()] for ln in out.splitlines() if ln.startswith("  bar ")]
        self.assertGreater(len(bars), 8)
        self.assertAlmostEqual(bars[2][1] - bars[2][0], 0.5, delta=0.03)   # 120 BPM: a beat every half second

    def test_beats_run_to_the_end_of_a_song_that_thins_out(self):
        """Busy drums in the first half, the kick alone in the second: librosa's default trim of «trailing beats with weak
        onsets» stopped this grid at 7.78 s of 16 (a real 55-s song at 29.58 s)."""
        x = song(2, secs=16.0, bpm=120)
        rng, h = np.random.default_rng(3), int(0.01 * SR)
        for i in range(0, int(8 * SR), int(0.25 * SR)):                    # hi-hats on the eighths until 8 s
            x[i:i + h] += 0.5 * rng.standard_normal(h) * np.exp(-np.arange(h) / (0.002 * SR))
        wav(os.path.join(self.d, "thins.wav"), x)
        code, out = run_ve("beats", os.path.join(self.d, "thins.wav"), "--bpm", "120")
        self.assertEqual(code, 0, out)
        last, length = map(float, re.search(r"beats to ([\d.]+) s of ([\d.]+) s", out).groups())
        self.assertEqual(length, 16.0)
        self.assertGreater(last, 14.0, out)                                 # the kicks go on to 15.5 s; trimmed: 7.78

    def test_a_caption_that_cannot_fit_stops_the_render(self):
        spec = self.spec("wide", captions=[{"t": 0, "end": 2, "text": "Supercalifragilisticexpialidocious" * 2}])
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            ve.main(["render", spec])
        self.assertIn("does not fit", str(e.exception.code))

    def test_a_long_caption_is_wrapped_into_the_safe_zone(self):
        spec = ve.load_spec(self.spec("long", captions=[
            {"t": 0, "end": 3, "text": "Country, rock or soul: which one would your dad keep forever?", "kind": "question",
             "size": 40}]))
        (c, ok, note, img), = ve.measure_captions(spec, 480, 854)
        self.assertTrue(ok, note)
        bb = img.getchannel("A").getbbox()
        self.assertGreaterEqual(bb[0], 480 * 0.06 - 0.5)
        self.assertLessEqual(bb[2], 480 * 0.94 + 0.5)
        self.assertGreaterEqual(bb[1], 854 * 0.14 - 0.5)
        self.assertLessEqual(bb[3], 854 * 0.65 + 0.5)
        self.assertGreater(bb[3] - bb[1], 80)        # more than one line: it was wrapped

    def test_a_bare_caption_has_no_box_and_stays_in_the_safe_zone(self):
        spec = ve.load_spec(self.spec("bare", captions=[
            {"t": 0, "end": 6, "text": "And I miss you more than words can say tonight", "kind": "bare", "y": 0.5}]))
        (c, ok, note, img), = ve.measure_captions(spec, 480, 854)
        self.assertTrue(ok, note)
        a = np.asarray(img.getchannel("A"))
        bb = img.getchannel("A").getbbox()
        self.assertGreaterEqual(bb[0], 480 * 0.06 - 0.5)
        self.assertLessEqual(bb[2], 480 * 0.94 + 0.5)
        self.assertLess((a[bb[1]:bb[3], bb[0]:bb[2]] > 0).mean(), 0.6)  # letters and outline only: a box fills it all
        rgb = np.asarray(img.convert("RGB"))[a > 200]
        self.assertTrue((rgb.min(axis=1) > 200).any() and (rgb.max(axis=1) < 60).any())  # white letters, dark outline

    def test_a_wrapped_caption_leaves_no_word_alone(self):
        from PIL import Image, ImageDraw
        d = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        fnt = ve.font(ve.fonts_of(ve.load_spec(self.spec("w")))["bold"], 28)
        maxw = d.textlength("Mom, I still pick up the", font=fnt) + 2  # greedy leaves «phone» alone
        lines = ve.wrap(d, "Mom, I still pick up the phone", fnt, maxw)
        self.assertEqual(len(lines), 2)
        self.assertGreater(len(lines[1].split()), 1, lines)
        self.assertEqual(ve.wrap(d, "Mom, I still\npick up the phone", fnt, 999), ["Mom, I still", "pick up the phone"])

    def emoji_spec(self, name, text, x):
        # the bold font stands in for the emoji font: Linux CI has no colour emoji, and the layout is the same code
        bold = ve.fonts_of({})["bold"]
        return ve.load_spec(self.spec(name, fonts={"emoji": bold}, captions=[
            {"t": 0, "end": 6, "text": text, "kind": "thought", "y": 0.16, "x": x, "size": 40}]))

    def test_emoji_alone_sits_where_x_puts_it_without_asterisks(self):
        (c, ok, note, img), = ve.measure_captions(self.emoji_spec("emoji", "|OO", 0.6), 480, 854)
        self.assertTrue(ok, note)
        bb = img.getchannel("A").getbbox()
        self.assertGreaterEqual(bb[0], 480 * 0.6 - 1)  # nothing left of x: no «**» of an empty thought line
        self.assertLess(bb[0], 480 * 0.6 + 12)         # and the glyphs start at x, not centred
        self.assertGreater(bb[3] - bb[1], 34)          # sized by `size`, not the 26-px emoji of a thought line

    def test_a_row_of_emoji_is_pushed_back_inside_the_side_margin(self):
        (c, ok, note, img), = ve.measure_captions(self.emoji_spec("emoji2", "|OOO", 0.95), 480, 854)
        self.assertTrue(ok, note)
        bb = img.getchannel("A").getbbox()
        self.assertLessEqual(bb[2], 480 * 0.94 + 0.5)              # the whole row, not one emoji's width
        self.assertGreater(bb[2] - bb[0], 2.5 * (bb[3] - bb[1]))   # all three drawn side by side

    def test_x_or_an_unknown_kind_is_refused(self):
        for cap, words in (({"text": "Mom", "kind": "bare", "x": 0.9}, "`x` places a thought caption only"),
                           ({"text": "Mom", "kind": "site"}, "kind «site» unknown")):
            with self.assertRaises(SystemExit) as e:
                ve.load_spec(self.spec("xbare", captions=[{"t": 0, "end": 6, **cap}]))
            self.assertIn(words, str(e.exception.code))

    def test_a_word_in_the_closing_fade_fails(self):
        words = os.path.join(self.d, "a.words.json")
        with open(words, "w") as f:  # the ElevenLabs shape: song seconds in ms
            json.dump({"words_timestamps": [{"word": "you're", "start_ms": 8700, "end_ms": 8860}]}, f)
        songs = [{"file": "a.wav", "at": 0.0, "song_at": 3.0, "words": "a.words.json"}]
        code, out = self.render_check(self.spec("fade-cut", songs=songs))  # the word at 5.70 s, fade 5.6–6.0
        self.assertIn("FAIL  the end does not cut a sung word: sung inside the closing fade 5.60–6.00 s: you're@5.7", out)
        # the same word ends at 5.86 s; a video ending at 6.3 s fades from 5.9 s — the word is whole before the fade
        code, out = self.render_check(self.spec("fade-ok", songs=songs, end=6.3, fade_out=0.4,
                                                picture=[{"take": "take.mp4", "from": 0, "to": 6.0},
                                                         {"take": "take.mp4", "from": 5.7, "to": 6.0}]))
        self.assertIn("PASS  the end does not cut a sung word", out)

    def test_a_long_word_shrinks_the_font_and_that_is_no_failure(self):
        from PIL import Image, ImageDraw
        spec = ve.load_spec(self.spec("shrink"))
        word, d = "Incomprehensibilities", ImageDraw.Draw(Image.new("RGB", (10, 10)))
        inner = 480 * (1 - 2 * spec["safe"]["side"]) - 2 * 14
        bold = ve.fonts_of(spec)["bold"]
        size = next(z for z in range(10, 200) if d.textlength(word, font=ve.font(bold, z)) > inner)  # just too wide
        spec["captions"] = [{"t": 0, "end": 3, "text": word, "size": size}]
        (c, ok, note, on), = ve.caption_rows(spec, 480, 854)
        self.assertTrue(ok, note)                    # the font only fits the text: no row fails on it
        self.assertIn(f"font {size}→", note)         # one word cannot wrap: the font had to shrink to fit

    def test_a_plate_under_22_px_fails_and_says_shorten_or_split(self):
        spec = ve.load_spec(self.spec("small", captions=[
            {"t": 0, "end": 3, "text": "Grandpa thinks it's the radio.", "kind": "plate", "size": 16},
            {"t": 3, "end": 6, "text": "He thinks it's the radio.", "kind": "plate", "size": 22}]))
        (small, ok, note, _), (fine, ok22, note22, _) = ve.measure_captions(spec, 480, 854)
        self.assertFalse(ok, note)                   # a tester could not read size 16 on a phone
        self.assertIn("too small to read on a phone (16 px at 854, at least 22)", note)
        self.assertIn("split it", note)
        self.assertTrue(ok22, note22)
        (fine,) = ve.measure_captions(ve.load_spec(self.spec("small-1080", captions=[spec["captions"][1]])), 1080, 1920)
        self.assertTrue(fine[1], fine[2])            # the same 22 drawn at the published size passes too

    def test_a_spec_may_not_narrow_the_safe_zone(self):
        for side, v in (("top", 0.02), ("bottom", 0.2), ("side", 0.01)):
            with self.assertRaises(SystemExit) as e:
                ve.load_spec(self.spec("narrow-" + side, safe={side: v}))
            self.assertIn(f"safe zone narrower than Meta's ({side} {v}", str(e.exception.code))
        self.assertEqual(ve.load_spec(self.spec("meta", safe={"top": 0.14}))["safe"]["top"], 0.14)   # Meta's own value passes
        self.assertEqual(ve.load_spec(self.spec("wide", safe={"top": 0.2}))["safe"], {"top": 0.2, "bottom": 0.35, "side": 0.06})


def coded_take(path, secs=26.0, fps=24, seed=0, clicks=None):
    """A take whose every frame differs from its neighbours (grey level by frame number), a click at every whole second
    unless the seconds are given."""
    sr, n = SR, int(secs * fps)
    x = 0.002 * np.random.default_rng(5).standard_normal(int(secs * sr))
    for s in range(1, int(secs)) if clicks is None else clicks:
        at = int(s * sr)
        x[at:at + 300] += 0.6 * np.sin(2 * np.pi * 3000 * np.arange(300) / sr)
    a = str(path) + ".wav"
    wav(a, x)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "48x86", "-r", str(fps),
                          "-i", "-", "-i", a, "-vf", "scale=480:854:flags=neighbor", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                          "-preset", "ultrafast", "-crf", "12", "-c:a", "aac", "-b:a", "256k", "-shortest", str(path)],
                         stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(bytes([20 + ((i + seed) * 13) % 215]) * (48 * 86))
    p.stdin.close()
    p.wait()


def frame_levels(video):
    """Grey level of every frame of a file, top of the frame (captions sit lower)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", "crop=iw:ih/10:0:0,scale=4:4,format=gray", "-f", "rawvideo",
                          "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 16).mean(1)


# ---------------------------------------------------------------- the assembly: whole frames, sound under its picture

@unittest.skipUnless(shutil.which("ffmpeg"), "no ffmpeg")
class BasicEdits(unittest.TestCase):
    """Trim, insert, sound on top, the look at the result: each measured on the finished file."""

    @classmethod
    def setUpClass(cls):
        cls.d = reel_edit("ve-basic-")
        coded_take(os.path.join(cls.d, "a.mp4"))
        coded_take(os.path.join(cls.d, "b.mp4"), secs=8.0, seed=100)
        cls.a, cls.b = frame_levels(os.path.join(cls.d, "a.mp4")), frame_levels(os.path.join(cls.d, "b.mp4"))
        t = np.arange(10 * SR) / SR
        wav(os.path.join(cls.d, "hot.wav"), 0.98 * np.sin(2 * np.pi * 220 * t))
        rng = np.random.default_rng(11)
        wav(os.path.join(cls.d, "whoosh.wav"), 0.5 * rng.standard_normal(SR) * np.hanning(SR))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.dirname(cls.d), True)

    def spec(self, name, **kw):
        s = {"size": [480, 854], "fps": 24, "out": name + ".mp4", "fade_out": 0}
        s.update(kw)
        p = os.path.join(self.d, name + ".json")
        json.dump(stamp(s, self.d), open(p, "w"))
        return p

    def render(self, name, **kw):
        spec = self.spec(name, **kw)
        code, out = run_ve("render", spec)
        self.assertEqual(code, 0, out)
        return spec, os.path.join(self.d, name + ".mp4")

    def piece(self, f, t, take="a.mp4"):
        return {"take": take, "from": f, "to": t}

    def placed(self, helper, spec, video):
        """The rows of a sound helper on a finished file."""
        return rows_of(helper, ve.pcm(video), ve.load_spec(spec))

    def test_a_trim_is_exact_to_the_frame(self):
        _, video = self.render("trim", picture=[self.piece(5.0, 8.0)])
        lv = frame_levels(video)
        self.assertEqual(len(lv), 72)
        self.assertAlmostEqual(lv[0], self.a[120], delta=2)              # frame 120 = 5.0 s
        self.assertAlmostEqual(lv[-1], self.a[191], delta=2)
        self.assertAlmostEqual(ve.duration(video), 3.0, delta=0.01)

    def test_an_insert_lands_where_the_spec_says(self):
        spec, video = self.render("insert", picture=[self.piece(0, 2.0), self.piece(1.0, 3.0, "b.mp4"), self.piece(2.0, 4.0)])
        lv = frame_levels(video)
        self.assertEqual(len(lv), 144)
        self.assertAlmostEqual(lv[47], self.a[47], delta=2)
        self.assertAlmostEqual(lv[48], self.b[24], delta=2)              # the first frame of the insert
        self.assertAlmostEqual(lv[96], self.a[48], delta=2)              # the take goes on where it stopped
        self.assertIn("PASS  picture is the pieces of the spec", rows_of(picture_matches, video, ve.load_spec(spec)))
        self.assertIn("PASS  sound of the takes with the picture", self.placed(take_sound_placed, spec, video))

    def test_pieces_between_frames_keep_sound_with_picture(self):
        # twelve pieces of 1.30 s, 31.2 frames each: the picture took 31, the sound 1.30 s, and it ended 92 ms off
        pieces = [self.piece(2.0 * i + 0.5, 2.0 * i + 1.8) for i in range(12)]
        spec, video = self.render("drift", picture=pieces)
        lv = frame_levels(video)
        self.assertEqual(len(lv), 12 * 31)                                  # no `end`: the whole frames of the pieces
        x = ve.pcm(video)
        frame = 11 * 31 + 12                                                # the click at second 23.0 of the take, in piece 12
        found = [t for t, _ in transients(x[int((frame / 24 - 0.3) * ve.SR):int((frame / 24 + 0.3) * ve.SR)], hp=1000, top=1)]
        self.assertAlmostEqual(found[0] + frame / 24 - 0.3, frame / 24, delta=0.01)   # the sound, on the frame
        self.assertAlmostEqual(lv[frame], self.a[round(23.0 * 24)], delta=2)          # and the picture of that moment
        self.assertIn("PASS  sound of the takes with the picture", self.placed(take_sound_placed, spec, video))
        loaded = ve.load_spec(spec)
        self.assertRegex(rows_of(cuts_on_the_plan, loaded), r"WARN  cuts on the plan: worst at 14\.21 s, -92 ms")
        takes = ve.take_audio_on_timeline(loaded, len(x))
        near = takes[int((frame / 24 - 0.3) * ve.SR):int((frame / 24 + 0.3) * ve.SR)]
        self.assertAlmostEqual(transients(near, hp=1000, top=1)[0][0], 0.3, delta=0.01)

    def test_pieces_with_whole_frames_are_on_the_plan(self):
        spec = ve.load_spec(self.spec("on-plan", picture=[self.piece(1.0, 3.0), self.piece(5.0, 7.0)]))
        self.assertEqual(rows_of(cuts_on_the_plan, spec), "")

    def test_a_first_piece_that_rounds_down_renders(self):
        for f in (0.3, 1.01, 2.0417):                                       # adelay on the first input ended the mix at 10 ms
            with self.subTest(f=f):
                spec, video = self.render("first-down", picture=[self.piece(f, f + 2.0), self.piece(5.1, 6.1)])
                self.assertAlmostEqual(ve.duration(video), 3.0, delta=0.05)

    def test_the_sound_of_a_later_piece_stays_under_its_picture(self):
        take = os.path.join(self.d, "take-d.mp4")
        coded_take(take, secs=4.0, clicks=[2.03])
        # 1.02 is 24.48 frames: the picture starts on frame 24, 20 ms earlier in the take than the sound
        _, video = self.render("later", picture=[self.piece(0.1, 2.1), self.piece(1.02, 3.02, "take-d.mp4")])
        x = ve.pcm(video)
        found = transients(x[int(2.8 * ve.SR):int(3.3 * ve.SR)], hp=1000, top=1)[0][0]
        self.assertAlmostEqual(found + 2.8, 2.0 + (2.03 - 1.0), delta=0.008)  # the click 1.03 s after the piece's first frame

    def test_stereo_takes_stay_stereo_beside_a_mono_sound(self):
        take = os.path.join(self.d, "stereo.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=480x854:r=24:d=4", "-f", "lavfi", "-i",
                        "anoisesrc=d=4:seed=1:a=0.1", "-f", "lavfi", "-i", "anoisesrc=d=4:seed=2:a=0.1", "-filter_complex",
                        "[1:a][2:a]join=inputs=2:channel_layout=stereo[a]", "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset",
                        "ultrafast", "-c:a", "aac", "-shortest", take], check=True)
        _, video = self.render("stereo-out", picture=[self.piece(0.1, 1.5, "stereo.mp4"), self.piece(2.0, 3.5, "stereo.mp4")],
                               sounds=[{"file": "whoosh.wav", "at": 1.0}])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-f", "f32le", "-ac", "2", "-"], capture_output=True).stdout
        a = np.frombuffer(raw, np.float32).reshape(-1, 2)
        self.assertLess(abs(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 0.9)

    def test_a_take_without_sound_in_joined_pieces_keeps_the_length(self):
        silent = os.path.join(self.d, "silent.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(self.d, "a.mp4"), "-an", "-c:v", "copy", silent], check=True)
        _, video = self.render("no-sound-run", picture=[self.piece(1.0, 3.0), self.piece(0.0, 1.0, "silent.mp4"),
                                                        self.piece(1.0, 4.0, "silent.mp4"), self.piece(4.0, 8.0, "silent.mp4")])
        streams = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=duration", "-of",
                                  "csv=p=0", video], capture_output=True, text=True).stdout
        self.assertAlmostEqual(float(streams), 10.0, delta=0.1)

    def test_clicks_beside_a_cut_stay_at_both_ends(self):
        take = os.path.join(self.d, "take-c.mp4")
        coded_take(take, secs=4.0, clicks=[1.03, 2.97])
        # 1.025 rounds up past the first click and 2.975 down past the second: the sound keeps its seconds anyway
        _, video = self.render("clicks", picture=[self.piece(1.025, 2.975, "take-c.mp4"), self.piece(5.1, 6.1)])
        self.assertAlmostEqual(frame_levels(video)[0], frame_levels(take)[25], delta=2)
        x = ve.pcm(video)
        self.assertAlmostEqual(transients(x[:int(0.3 * ve.SR)], hp=1000, top=1)[0][0], 0.005, delta=0.01)
        at = 2.97 - 1.025                                                   # the first piece cannot start before zero
        self.assertAlmostEqual(transients(x[int((at - 0.1) * ve.SR):int((at + 0.1) * ve.SR)], hp=1000, top=1)[0][0], 0.1, delta=0.01)

    def test_a_joint_inside_a_take_stays_seamless_between_frames(self):
        pieces = [self.piece(1.0, 2.03), self.piece(2.03, 4.0)]             # 48.72 frames: both sides land on frame 49
        spec, video = self.render("joint", picture=pieces)
        np.testing.assert_allclose(frame_levels(video), self.a[24:96], atol=2)
        graph = ve.audio_graph(ve.load_spec(spec), 2)
        self.assertEqual(graph.count(":a]atrim=1.0:4.0,"), 1)               # one stretch of sound: nothing to dip or to jump
        self.assertNotIn("afade", graph)

    def test_a_joint_after_a_first_piece_goes_on_from_its_sound(self):
        spec = self.spec("joint-first", picture=[self.piece(1.025, 2.0), self.piece(2.0, 3.0)])
        first, second = ve.laid_out(ve.load_spec(spec))
        self.assertEqual(first["sound"], 0.0)                               # it cannot start before zero
        self.assertAlmostEqual(second["sound"], 2.0 - 1.025, places=6)      # where the one stretch of sound is

    def test_the_sound_is_not_cut_at_its_first_stretch(self):
        # amix lost its timestamps when its first input ended: half of the renders of this spec, whose second stretch is queued
        # from the start, came out with the sound cut
        pieces = [self.piece(0.0, 0.375), self.piece(0.0, 2.0, "b.mp4")]
        for i in range(6):
            _, video = self.render("stamped", picture=pieces)
            self.assertAlmostEqual(ve.duration(video), 2.375, delta=0.05)
            self.assertAlmostEqual(len(ve.pcm(video)) / ve.SR, 2.375, delta=0.05)

    def test_a_take_without_sound_all_the_way_stays_under_its_picture(self):
        short = os.path.join(self.d, "short-sound.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(self.d, "a.mp4"), "-c:v", "copy", "-t", "26", "-af",
                        "atrim=0:2.5", short], check=True)
        _, video = self.render("late", picture=[self.piece(0.0, 4.0, "short-sound.mp4"), self.piece(1.0, 3.0)])
        x = ve.pcm(video)
        self.assertAlmostEqual(transients(x[int(4.8 * ve.SR):int(5.2 * ve.SR)], hp=1000, top=1)[0][0], 0.2, delta=0.01)

    def test_a_wrong_frame_and_a_wrong_take_are_seen(self):
        spec, video = self.render("right", picture=[self.piece(1.0, 3.0), self.piece(5.0, 7.0)])

        def rows(name, *pieces):
            return rows_of(picture_matches, video, ve.load_spec(self.spec(name, picture=list(pieces))))
        off = rows("off", self.piece(1.0, 3.0), self.piece(5.25, 7.25))
        self.assertIn("FAIL  picture is the pieces of the spec", off)
        self.assertIn("piece 2: its first frame is -6 frames off the take", off)     # 0.25 s at 24 fps
        self.assertIn("FAIL  picture is the pieces", rows("far", self.piece(1.0, 3.0), self.piece(15.0, 17.0)))
        self.assertRegex(rows("other", self.piece(1.0, 3.0), self.piece(5.0, 7.0, "b.mp4")), r"(FAIL|WARN)  picture is the pieces")

    def test_a_picture_laid_over_the_take_is_not_called_wrong(self):
        spec, video = self.render("plain", picture=[self.piece(1.0, 3.0)])
        path = os.path.join(self.d, "over.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", "drawbox=x=0:y=0:w=iw:h=ih*0.34:color=white:t=fill",
                        "-c:a", "copy", "-movflags", "+faststart", path], check=True)
        # a plate or a screen insert on a right file: a warning, never a FAIL
        self.assertRegex(rows_of(picture_matches, path, ve.load_spec(spec)),
                         r"WARN  picture is the pieces of the spec: .*no frame of its take")

    def test_a_still_shot_is_never_passed_as_the_right_moment(self):
        still = os.path.join(self.d, "still.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=480x854:r=24:d=8", "-f", "lavfi", "-i",
                        "anoisesrc=d=8:a=0.1", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", still],
                       check=True)
        spec, video = self.render("still-reel", picture=[self.piece(1.0, 3.0, "still.mp4")])
        wrong = ve.load_spec(self.spec("still-wrong", picture=[self.piece(5.0, 7.0, "still.mp4")]))
        self.assertIn("SKIP  picture is the pieces of the spec", rows_of(picture_matches, video, wrong))

    def test_sound_late_against_the_picture_is_seen(self):
        spec, video = self.render("late", picture=[self.piece(1.0, 7.0)])
        late = os.path.join(self.d, "late2.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-af", "adelay=100:all=1,atrim=0:6", "-c:v", "copy", late],
                       check=True)
        self.assertRegex(self.placed(take_sound_placed, spec, late), r"WARN  sound of the takes with the picture: worst [+-]1\d\d ms")

    def test_impossible_specs_are_refused_in_words(self):
        for name, kw, words in (
                ("past", {"picture": [self.piece(5.0, 12.0, "b.mp4")]}, "has 8.00 s of picture"),
                ("short", {"picture": [self.piece(0, 2.0)], "end": 3.0}, "past the picture"),
                ("sum-of-seconds", {"picture": [self.piece(2.0 * i + 0.5, 2.0 * i + 1.8) for i in range(12)], "end": 15.6},
                 "past the picture"),
                ("back", {"picture": [self.piece(5.0, 3.0)]}, "before to"),
                ("tiny", {"picture": [self.piece(1.0, 1.01)]}, "shorter than one frame"),
                ("typo", {"picture": [self.piece(0, 2.0)], "take_gain": 10}, "unknown key take_gain"),
                ("speed", {"picture": [{**self.piece(0, 2.0), "speed": 2}]}, "unknown key speed in picture"),   # no retiming
                ("blink", {"picture": [self.piece(0, 2.0)], "lines": [{"text": "Oh", "t": 1.0, "end": 1.05}]}, "at least 0.1 s")):
            with self.subTest(name), self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
                ve.main(["render", self.spec(name, **kw)])
            self.assertIn(words, str(e.exception.code))
        ve.load_spec(self.spec("comment", picture=[self.piece(0, 2.0)], note="why", _todo="later"))  # comments stay allowed

    def test_a_silent_mix_is_named(self):
        silent = os.path.join(self.d, "mute.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(self.d, "a.mp4"), "-an", "-c:v", "copy", silent], check=True)
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            ve.main(["render", self.spec("mute-reel", picture=[self.piece(0, 2.0, "mute.mp4")])])
        self.assertIn("the mix is silent", str(e.exception.code))

    def test_a_cut_does_not_click(self):
        tone = os.path.join(self.d, "tone.mp4")
        t = np.arange(4 * SR) / SR
        wav(tone + ".wav", 0.3 * np.sin(2 * np.pi * 440 * t))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=gray:s=480x854:r=24:d=4", "-i", tone + ".wav",
                        "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
                        tone], check=True)
        _, video = self.render("click", picture=[self.piece(0, 1.0, "tone.mp4"), self.piece(2.0416667, 3.0416667, "tone.mp4")])
        x = ve.pcm(video)
        hi = ve.highpass(x, 4000)
        cut, calm = hi[int(0.9 * ve.SR):int(1.1 * ve.SR)], hi[int(0.3 * ve.SR):int(0.7 * ve.SR)]
        self.assertLess(ve.db(np.abs(cut).max()) - ve.db(ve.rms(x)), -45)   # without a fade: about −8 dB
        self.assertLess(np.abs(calm).max(), 0.02)

    def test_no_hard_clip_when_the_takes_go_over_a_mastered_song(self):
        _, video = self.render("hot", picture=[self.piece(1.0, 6.0)], take_gain_db=10,
                               songs=[{"file": "hot.wav", "at": 0, "song_at": 0}])
        x = ve.pcm(video)[int(1.1 * ve.SR):int(1.9 * ve.SR)]                # between two clicks
        sp = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        f = np.fft.rfftfreq(len(x), 1 / ve.SR)

        def level(hz):
            return 20 * np.log10(sp[(f > hz - 15) & (f < hz + 15)].max())
        self.assertLess(level(1100) - level(220), -60)                      # the 5th harmonic of a hard clip: −42 dB

    def test_a_sound_on_top_is_placed(self):
        sounds = [{"file": "whoosh.wav", "at": 2.0, "gain_db": -3}]
        spec, video = self.render("fx", picture=[self.piece(1.0, 6.0)], sounds=sounds)
        self.assertRegex(self.placed(sounds_placed, spec, video), r"PASS  sound whoosh\.wav at 2\.00 s: found [+-]\d ms from its place")
        _, plain = self.render("fx-none", picture=[self.piece(1.0, 6.0)])
        self.assertIn("FAIL  sound whoosh.wav at 2.00 s: not found in the file", self.placed(sounds_placed, spec, plain))
        moved = self.spec("fx-moved", picture=[self.piece(1.0, 6.0)], sounds=[{**sounds[0], "at": 2.1}])
        self.assertRegex(self.placed(sounds_placed, moved, video), r"WARN  sound whoosh\.wav at 2\.10 s: found \+1\d\d ms")

    def test_a_steady_tone_is_never_failed_on_a_chance_peak(self):
        t = np.arange(2 * SR) / SR
        wav(os.path.join(self.d, "beep.wav"), 0.3 * np.sin(2 * np.pi * 880 * t))
        spec, video = self.render("beep", picture=[self.piece(1.0, 6.0)], sounds=[{"file": "beep.wav", "at": 2.0}])
        self.assertNotIn("FAIL  sound beep.wav", self.placed(sounds_placed, spec, video))

    def test_a_sound_past_the_end_is_refused(self):
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            ve.main(["render", self.spec("fx-late", picture=[self.piece(1.0, 3.0)], sounds=[{"file": "whoosh.wav", "at": 2.5}])])
        self.assertIn("past the end", str(e.exception.code))

    def test_a_part_of_a_sound_can_be_taken(self):
        sounds = [{"file": "whoosh.wav", "at": 1.0, "from": 0.25, "to": 0.75}]
        spec, video = self.render("fx-cut", picture=[self.piece(1.0, 6.0)], sounds=sounds)
        self.assertRegex(self.placed(sounds_placed, spec, video), r"PASS  sound whoosh\.wav at 1\.00 s")

    def test_the_takes_sound_can_be_replaced(self):
        _, video = self.render("voice-over", picture=[self.piece(1.0, 6.0)], take_gain_db=-120,
                               sounds=[{"file": "whoosh.wav", "at": 2.0}])
        x = ve.pcm(video)
        self.assertLess(ve.db(ve.rms(x[int(0.5 * ve.SR):int(1.5 * ve.SR)])), -70)   # the clicks of the take are gone
        self.assertGreater(ve.db(ve.rms(x[int(2.2 * ve.SR):int(2.8 * ve.SR)])), -30)

    def test_the_end_fades_the_takes_too(self):
        _, video = self.render("tail", picture=[self.piece(0.2, 3.9)], fade_out=0.4)
        x = ve.pcm(video)
        self.assertLess(ve.rms(x[-ve.SR // 50:]), 0.25 * ve.rms(x[ve.SR // 2:-ve.SR]))

    def test_the_end_fades_laid_sound_too(self):
        _, video = self.render("tail-fx", picture=[self.piece(0.2, 3.9)], take_gain_db=-120, fade_out=0.4,
                               sounds=[{"file": "hot.wav", "at": 0}])
        x = ve.pcm(video)
        self.assertLess(ve.rms(x[-ve.SR // 50:]), 0.05 * ve.rms(x[ve.SR:-ve.SR]))     # it used to run into the last frame

    def test_the_mix_is_limited(self):
        _, video = self.render("lim", picture=[self.piece(1.0, 3.0)], take_gain_db=12,
                               songs=[{"file": "hot.wav", "at": 0, "song_at": 0}])
        self.assertLess(np.abs(ve.pcm(video)).max(), 1.0)

    def test_the_format_the_platforms_read(self):
        spec, video = self.render("fmt", picture=[self.piece(1.0, 4.0)])
        code, out = run_ve("check", spec)
        self.assertIn("PASS  file: h264 yuv420p 480×854, aac 48000 Hz 2 ch, moov first, 3.00 s of 3.00", out)
        self.assertIn("FAIL  file: 480×854, the published file is 1080×1920", run_ve("check", spec, "--final")[1])
        slow = os.path.join(self.d, "slow.mp4")                             # moov at the end
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-c", "copy", slow], check=True)
        self.assertIn("FAIL  file: moov is not at the front", run_ve("check", spec, "--video", slow)[1])
        short = os.path.join(self.d, "short-pic.mp4")                       # picture 1 s shorter than its sound
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", "2", "-i", video, "-i", video, "-map", "0:v", "-map", "1:a", "-c", "copy",
                        "-movflags", "+faststart", short], check=True)
        self.assertRegex(run_ve("check", spec, "--video", short)[1], r"FAIL  file: picture 2\.\d\d s and sound 3\.00 s")

    def test_ends_and_cuts_are_on_the_list_to_look_at(self):
        spec = ve.load_spec(self.spec("look", picture=[self.piece(0, 2.0), self.piece(5.0, 7.0)]))
        times = [round(t, 3) for t, _ in ve.ends_and_cuts(spec)]
        self.assertEqual(times, [0.0, round(2 - 1 / 24, 3), 2.0, round(4 - 1 / 24, 3)])

    def test_a_sheet_of_many_moments_stays_readable_page_by_page(self):
        from PIL import Image
        _, video = self.render("pages", picture=[self.piece(0, 12.0)])
        tiles = [(i * 0.1, f"m{i}") for i in range(100)]
        pages = ve.sheet(video, tiles, ve.Path(self.d) / "sheet.jpg")
        self.assertGreater(len(pages), 2)
        for p in pages:
            w, h = Image.open(p).size
            self.assertLessEqual(max(w, h), ve.VIEW_EDGE)
            self.assertLessEqual(np.ceil(w / 28) * np.ceil(h / 28), ve.VIEW_TOKENS)
        self.assertEqual(Image.open(pages[0]).size[0] // ve.SHEET_W, 8)      # the frames are not shrunk to fit

    def test_view_gives_pages_of_frames_and_check_its_one_sheet(self):
        spec, video = self.render("seen", picture=[self.piece(0, 3.0), self.piece(5.0, 8.0)])
        out = os.path.join(self.d, "seen.view.jpg")
        code, log = run_ve("view", video, "--spec", spec, "--every", "1", "--out", out)
        self.assertEqual(code, 0, log)
        self.assertIn("9 frames", log)                # the two ends, both sides of the cut, a frame a second
        self.assertTrue(os.path.exists(out))
        self.assertIn("Frames to look at", run_ve("check", spec, "--sheet")[1])
        self.assertTrue(os.path.exists(os.path.join(self.d, "seen.ve-sheet.jpg")))


# ---------------------------------------------------------------- the road: intake, the line's level, finish, final

class LinearPath(unittest.TestCase):
    """The main road (SKILL.md): the hand-off in, the song from frame 0, the line's level set by the script, the
    published file in one encode, the folder out."""

    @classmethod
    def setUpClass(cls):
        cls.d = reel_edit("ve-linear-")
        room_take(os.path.join(cls.d, "room.mp4"), secs=4.0, shouts=((1.0, 1.6),), moves=())
        wav(os.path.join(cls.d, "a.wav"), song(1, secs=10.0))
        wav(os.path.join(cls.d, "bright.wav"), band_noise(4, 10.0, 0.05, (1000, 4000)))   # a song loud in the voice band
        json.dump([[0.1, 0.4, "la"]], open(os.path.join(cls.d, "a-words.json"), "w"))   # sung only before the line

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.dirname(cls.d), True)

    def spec(self, name, **kw):
        s = {"size": [480, 854], "fps": 24, "out": name + ".mp4", "fade_out": 0,
             "picture": [{"take": "room.mp4", "from": 0, "to": 4.0}],
             "captions": [{"t": 0.0, "end": 4.0, "text": "He has no idea.", "kind": "plate"}]}
        s.update(kw)
        p = os.path.join(self.d, name + ".json")
        json.dump(stamp(s, self.d), open(p, "w"))
        return p

    SONG = [{"file": "a.wav", "at": 0.0, "song_at": 0.0, "words": "a-words.json"}]
    LINE = [{"text": "Change it", "t": 1.0, "end": 1.6}]
    OPENING = "Listen to this"
    LINE_CAPS = [{"t": 0.0, "end": 0.8, "text": "\"Listen to this\"", "kind": "line"},    # the subtitles of reel()'s
                 {"t": 0.8, "end": 1.4, "text": "\"Change it\"", "kind": "line"}]       # opening and hero's line

    @staticmethod
    def level(x, a, b):
        return ve.db(ve.rms(x[int(a * ve.SR):int(b * ve.SR)]))

    def said(self, name, level, song="a.wav", **voice):
        """A reel whose take says the line at `level` over `song`, rendered and checked: (render's words, check's code and
        words, the levels the script set)."""
        said_take(os.path.join(self.d, name + "-take.mp4"), level, **voice)
        spec = self.spec(name, picture=[{"take": name + "-take.mp4", "from": 0, "to": 4.0}], lines=self.LINE,
                         songs=[{**self.SONG[0], "file": song}])
        code, out = run_ve("render", spec)
        self.assertEqual(code, 0, out)
        return out, run_ve("check", spec), ve.line_levels(ve.load_spec(spec))[0]

    def test_a_quiet_line_gets_a_gain_and_is_audible(self):
        out, (code, checked), lv = self.said("quiet-line", 0.012)
        self.assertGreater(lv["gain_db"], 4)                                # it was under the music
        self.assertIn(f"line «Change it»: gain {lv['gain_db']:+.1f} dB — voice +6.5 dB over the music in 1–4 kHz", out)
        m = re.search(r"PASS  line «Change it» audible: voice \+(\d+\.\d) dB over the music in 1–4 kHz, \+6 is heard", checked)
        self.assertTrue(m, checked)
        self.assertAlmostEqual(float(m.group(1)), 6.5, delta=0.5)           # measured in the finished file
        self.assertIn("\n0 FAIL, 0 WARN\nREADY", checked)
        self.assertEqual(code, 0, checked)

    def test_a_line_loud_enough_is_left_alone(self):
        out, (code, checked), lv = self.said("loud-line", 0.04)
        self.assertEqual(lv["gain_db"], 0.0)
        self.assertIn("PASS  line «Change it» audible", checked)

    def test_a_line_under_a_loud_pause_warns_or_fails_and_the_music_stays_level(self):
        # a project rule: the music does not dip under a line (three reels running it dipped 7–10 dB to reach +6).
        # Heard but under +6: a warning, the subtitle carries the words. Under the music: not heard, a FAIL
        out, (code, checked), lv = self.said("loud-pause", 0.03, song="bright.wav")
        self.assertTrue(0 <= lv["over_db"] < ve.VOICE_MIN, lv)              # the gain stopped at its ceiling, under +6
        self.assertRegex(checked, r"WARN  line «Change it» audible: voice \+\d+\.\d dB over the music in 1–4 kHz, \+6 is "
                                  r"heard with ease .* — the music does not dip under a line \(a project rule\), "
                                  r"the subtitle carries the words")
        self.assertIn("\n0 FAIL, 1 WARN\nREADY", checked)                  # the user hears of it, the reel goes
        self.assertEqual(code, 0, checked)
        out, (code, checked), lost = self.said("lost-line", 0.03, song="bright.wav", band=(200, 900))   # little in 1–4 kHz
        self.assertLess(lost["over_db"], 0, lost)
        self.assertRegex(checked, r"FAIL  line «Change it» audible: voice -\d+\.\d dB over the music in 1–4 kHz, .* — the voice "
                                  r"is under the music, the line is not heard: a quieter pause \(creative-director")
        self.assertEqual(code, 1, checked)
        spec = ve.load_spec(os.path.join(self.d, "loud-pause.json"))
        self.assertNotIn("bandpass", ve.audio_graph(spec, 1, 0.0, ve.line_levels(spec)))   # no filter on the music at all
        both = {}                                                           # and measured: the song alone, laid with the
        for name, gain in (("plain", 0.0), ("lifted", 9.0)):                # line's gain and without it, is the same sound
            path = os.path.join(self.d, name + ".wav")
            quiet(ve.mix_wav, {**spec, "take_gain_db": -120}, path, [{"gain_db": gain, "over_db": 1.0}])
            both[name] = ve.pcm(path)
        band = lambda x: ve.db(ve.rms(ve.speech_band(x[int(1.0 * ve.SR):int(1.6 * ve.SR)])))
        self.assertAlmostEqual(band(both["lifted"]), band(both["plain"]), delta=0.1)

    def test_the_song_comes_in_where_the_hand_off_says(self):
        late = self.spec("late-song", take_gain_db=-120, songs=[{"file": "a.wav", "at": 1.0, "song_at": 0.0}],
                         _handoff={"enters_at": 0.5})
        self.assertEqual(run_ve("render", late)[0], 0)
        code, out = run_ve("check", late)
        self.assertIn("FAIL  the song comes in on time and on sound: first song at 1.00 s (the hand-off: enters_at 0.50 s)", out)
        self.assertIn("NOT READY", out)
        self.assertEqual(code, 1)

    def speech_reel(self, name, pause=(0.9, 1.6), **cd):
        """A reel that opens with a spoken line: a person speaks 0–3 s with a natural pause between the words, the song
        comes in at 3.0 s and plays to the end, 5 s in all; no hero line."""
        reel = self.reel(name, cd={"opening": {"who": "Mom", "text": self.OPENING, "end": 3.0}, "line": None,
                                   "song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 3.0},
                                   "captions": [{"t": 0, "end": 5.0, "text": "He has no idea.", "kind": "hook"},
                                                {"t": 0, "end": 3.0, "text": "\"Listen to this\"", "kind": "line"}], **cd},
                         sv={"keep": [[0.0, 5.0]], "opening_in_take": {"t": 0.0, "end": 3.0, "how": "measured"}})
        sv = json.load(open(os.path.join(reel, "handoff-sv.json")))
        sv.pop("line_in_take")
        json.dump(sv, open(os.path.join(reel, "handoff-sv.json"), "w"))
        x = band_noise(8, 5.0, 0.001)
        for a, b in ((0.0, pause[0]), (pause[1], 2.9)):                     # words, a pause, words
            i, j = int(a * SR), int(b * SR)
            x[i:j] += band_noise(9, (j - i) / SR, 0.03, (300, 3000))[:j - i]
        pictured(os.path.join(reel, "take.mp4"), x, 5.0)
        json.dump({"words_timestamps": [{"word": "la", "start": 0.5, "end": 0.8}]}, open(os.path.join(reel, "song.json"), "w"))
        return reel

    def test_three_seconds_of_speech_then_the_song(self):
        reel = self.speech_reel("reel-speech")
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertIn(f"line «{self.OPENING}»: gain ", out)
        self.assertIn("no music under it (before the song comes in)", out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(json.load(open(path))["songs"][0]["at"], 3.0)      # the song from its own 0 at enters_at
        lv = ve.line_levels(ve.load_spec(path))[0]
        self.assertTrue(lv["alone"])
        self.assertGreater(lv["gain_db"], -1.0, lv)                         # the silent start does not sink its ceiling
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn(f"PASS  a voice in the first 3 s: «{self.OPENING}» from 0.00 s", out)
        self.assertIn("PASS  the song comes in on time and on sound: first song at 3.00 s (the hand-off: enters_at 3.00 s)", out)
        self.assertIn("PASS  sound from the first frame, no silence", out)
        self.assertIn(f"PASS  line «{self.OPENING}» audible: no music under it", out)
        self.assertIn("PASS  the scenario's opening is in the spec", out)
        self.assertEqual(code, 0, out)
        mix = ve.pcm(os.path.join(reel, "edit", "reel-v1.mp4"))
        self.assertLess(self.level(mix, 1.0, 1.5), ve.HOLE_DB)               # the pause is a real «hole» by level …
        self.assertGreater(self.level(mix, 1.6, 2.9), self.level(mix, 3.5, 4.5) - 12)   # … and the voice is not muted
        spec = json.load(open(path))                                       # the take muted: no voice in the first 3 s
        json.dump({**spec, "take_gain_db": -120, "out": "muted.mp4"}, open(path, "w"))
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn("FAIL  a voice in the first 3 s: «Listen to this» from 0.00 s, its loudest half", out)
        self.assertIn("FAIL  sound from the first frame, no silence: silent half-seconds at 0.0, 0.5", out)   # an empty start
        self.assertEqual(code, 1)

    def test_the_song_comes_in_where_the_opening_voice_ends(self):
        # a cold review: the voice 0–1.0 s, room noise to 3.0 s, opening.end = enters_at = 3.0 — intake
        # and check were READY with 2 s of nothing between the line and the song (the noise is over the silence floor)
        reel = self.speech_reel("reel-gap", pause=(0.5, 0.5))
        sv = json.load(open(os.path.join(reel, "handoff-sv.json")))
        json.dump({**sv, "opening_in_take": {"t": 0.0, "end": 1.0, "how": "measured"}},
                  open(os.path.join(reel, "handoff-sv.json"), "w"))
        x = band_noise(8, 5.0, 0.01)                                      # room noise over −45 dB all along
        x[:SR] += band_noise(9, 1.0, 0.03, (300, 3000))                  # the voice, 0–1 s
        pictured(os.path.join(reel, "take.mp4"), x, 5.0)
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the song comes in at 3.00 s (the scenario's song.enters_at), the opening's voice ends "
                      "at 1.00 s in the take — 2.00 s with no voice and no song", out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn("PASS  sound from the first frame, no silence", out)   # the hole the silence row cannot see …
        self.assertIn("FAIL  the song comes in on time and on sound: first song at 3.00 s", out)   # … is caught here
        self.assertEqual(code, 1)
        spec = json.load(open(path))                 # the song moved by hand to the voice's end: its sung lines' captions
        spec["songs"][0]["at"] = 1.2                 # stay where the scenario timed them — a FAIL, never a quiet READY
        json.dump({**spec, "out": "moved.mp4"}, open(path, "w"))
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn("FAIL  the song comes in on time and on sound: first song at 1.20 s (the hand-off: enters_at 3.00 s)", out)
        self.assertIn("songs[0].at 1.20 s, the scenario's song.enters_at 3.00 s — the song's second is the scenario's", out)
        self.assertEqual(code, 1)
        code, out = run_ve("intake", reel)                                # intake on the same files: the same verdict
        self.assertEqual(code, 1, out)
        self.assertIn("2.00 s with no voice and no song", out)
        # the hand-off's seconds are hundredths: a voice ending 2.45 under enters_at 2.40 is the 0.05 allowed
        spec = {"songs": [{"at": 2.4}], "fps": 24, "lines": [{"text": self.OPENING, "t": 0.0, "end": 2.45}],
                "_handoff": {"opening": self.OPENING, "enters_at": 2.4}}
        self.assertIsNone(ve.song_entry_problem(spec))
        spec["lines"][0]["end"] = 2.46
        self.assertIn("the song starts 0.06 s over the voice", ve.song_entry_problem(spec))
        # the gap is the scenario's: a voice ending 2.48 under enters_at 3.00 is 0.52 s, and songs[0].at 2.96 — within its
        # frame of 3.00 — does not make it 0.48 (intake failed, check passed: a cold review)
        spec = {"songs": [{"at": 2.96}], "fps": 24, "lines": [{"text": self.OPENING, "t": 0.0, "end": 2.48}],
                "_handoff": {"opening": self.OPENING, "enters_at": 3.0}}
        self.assertIn("3.00 s (the scenario's song.enters_at), the opening's voice ends at 2.48 s in the take — 0.52 s",
                      ve.song_entry_problem(spec))
        spec["songs"][0]["at"] = 1.2                                       # moved by hand: the number goes back
        self.assertIn("set songs[0].at back to 3 in the spec", ve.song_entry_problem(spec))

    def test_intake_wants_the_new_fields_of_the_hand_off(self):
        for name, cd, said in (
                ("no-hook", {"hook_code": None}, "creative-director: no `hook_code`"),
                ("no-shots", {"shots": []}, "creative-director: no `shots`"),
                ("no-opening", {"opening": None}, "the take carries `opening_in_take`, the scenario has no `opening`"),
                ("cue-near", {"song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 0.4, "cue": 0.2}},
                 "cue 0.2 s, enters_at 0.4 s — the song comes in 0.5–1 s after the touch that starts it"),
                ("cue-far", {"opening": {"who": "Mom", "text": self.OPENING, "end": 3.0},
                             "song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 3.0, "cue": 1.8}},
                 "cue 1.8 s, enters_at 3.0 s — the song comes in 0.5–1 s after the touch"),
                ("late-opening", {"opening": {"who": "Mom", "text": self.OPENING, "end": 3.8}}, "ends by 3.5 s"),
                ("no-enters", {"song": {"file": "song.wav", "words": "song.json", "song_at": 0}},
                 "creative-director song: no `enters_at`"),
                ("enters-off", {"song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 1.0}},
                 "enters_at 1.0 s, the opening ends at 0.4 s"),
                ("enters-early", {"song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 0.3}},
                 "enters_at 0.3 s, the opening ends at 0.4 s"),          # before the line ends, not only after
                ("old-call", {"post": {"brief": "b", "comment_call": None}}, "unknown field post.comment_call"),
                ("shots-word", {"shots": ["x"]}, "`shots` — one entry per shot, each with its `t` and `end` seconds")):
            with self.subTest(name=name):
                code, out = run_ve("intake", self.reel("reel-" + name, cd=cd))
                self.assertEqual(code, 1, out)
                self.assertIn(said, out)
        code, out = run_ve("intake", self.reel("reel-cuts-word", sv={"cuts_in_take": "x"}))
        self.assertEqual(code, 1, out)
        self.assertIn("seedance-video: `cuts_in_take` 'x' — a list of the take's seconds", out)
        reel = self.reel("reel-cuts", sv={"cuts_in_take": [1.0, 3.9, 0.2]})   # take seconds, kept from 0.5 s: 0.2 is cut
        self.assertEqual(run_ve("intake", reel)[0], 0)
        self.assertEqual(json.load(open(os.path.join(reel, "edit", "spec.json")))["_handoff"]["cuts"], [0.5, 3.4])
        reel = self.reel("reel-over-voice", sv={"opening_in_take": {"t": 0.5, "end": 1.0, "how": "measured"}})
        code, out = run_ve("intake", reel)                                # the voice to 0.5 s of the reel, the song at 0.4
        self.assertEqual(code, 1, out)
        self.assertIn("the song starts 0.10 s over the voice", out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertRegex(out, r"FAIL  the song comes in on time and on sound: .* the song starts 0\.10 s over the voice")
        self.assertEqual(code, 1)
        reel = self.reel("reel-no-opening-in-take")
        sv = json.load(open(os.path.join(reel, "handoff-sv.json")))
        sv.pop("opening_in_take")
        json.dump(sv, open(os.path.join(reel, "handoff-sv.json"), "w"))
        code, out = run_ve("intake", reel)
        self.assertIn("the scenario has an opening, the take hand-off has no `opening_in_take`", out)
        code, out = run_ve("intake", self.reel("reel-voice-late", sv={"keep": [[0.0, 4.0]],
                                                                      "opening_in_take": {"t": 3.1, "end": 3.4, "how": "manual"},
                                                                      "line_in_take": {"t": 1.5, "end": 2.1, "how": "measured"}}))
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the opening «Listen to this» starts at 3.10 s of the reel — a person speaks in the first 3 s", out)

    def test_the_end_card_carries_the_ending_phrase(self):
        call = "Send this to your sister."
        caps = [{"t": 0, "end": 2.5, "text": "He has no idea.", "kind": "hook"},
                {"t": 2.5, "end": 3.5, "text": "♪ and on it goes", "kind": "lyric"}]
        code, out = run_ve("intake", self.reel("reel-no-card", cd={"post": {"brief": "b", "send_call": call},
                                                                   "captions": caps}))
        self.assertEqual(code, 1, out)
        self.assertIn(f"FAIL  creative-director: post.send_call «{call}», and no plate on screen at the end carries it", out)
        # the take runs a little longer than the scenario (take_seconds rounded up, the whole take kept): the captions
        # end at 5.42 s of a 5.5-s reel, and the card is judged at their end, not at the take's
        caps = [{"t": 0, "end": 2.7, "text": "He has no idea.", "kind": "hook"},
                {"t": 2.7, "end": 5.42, "text": call, "kind": "hook"}, *self.LINE_CAPS]
        reel = self.reel("reel-card", cd={"post": {"brief": "b", "send_call": call}, "captions": caps},
                         sv={"keep": [[0.5, 6.0]]})
        said_take(os.path.join(reel, "take.mp4"), 0.03, secs=6.0)
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(ve.load_spec(path)["end"], 5.5)
        self.assertEqual(run_ve("render", path)[0], 0)
        self.assertIn(f"PASS  the end card names whom to send it to: «{call}» on the plate at the end",
                      run_ve("check", path)[1])
        caps = [{"t": 0, "end": 1.5, "text": "He has no idea.", "kind": "hook"},     # a plate at the end, the wrong words
                {"t": 1.5, "end": 3.0, "text": "Comment MOM", "kind": "hook"}]
        reel = self.reel("reel-other-card", cd={"post": {"brief": "b", "send_call": call}, "captions": caps})
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertIn(f"FAIL  creative-director: post.send_call «{call}», and no plate on screen at the end carries it "
                      "('Comment MOM')", out)
        path = os.path.join(reel, "edit", "spec.json")                    # and the finished file says the same
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn(f"FAIL  the end card names whom to send it to: creative-director: post.send_call «{call}»", out)
        self.assertEqual(code, 1)
        code, out = run_ve("intake", self.reel("reel-loss", cd={"post": {"brief": "b", "send_call": None}}))
        self.assertEqual(code, 0, out)                                    # a reel about a loss: no phrase, no card …
        path = os.path.join(self.d, "reel-loss", "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)                    # … and the check says so, for a forgotten field
        self.assertIn("WARN  the end card names whom to send it to: the post brief has no send_call", run_ve("check", path)[1])
        code, out = run_ve("intake", self.reel("reel-ask", cd={"post": {"brief": "b", "send_call": "Mom"}}))
        self.assertEqual(code, 1, out)                                    # a recipient, not the phrase: «Ask Mom.» passed
        self.assertIn("creative-director post: send_call 'Mom' — the whole ending phrase, «Send this to …»", out)

    def cut_take(self):
        """A take of three shots of 2 s — the test picture, colour bars, a plain colour field — under a quiet room."""
        path = os.path.join(self.d, "shots.mp4")
        if not os.path.exists(path):
            wav(path + ".wav", band_noise(8, 6.0, 0.003))
            src = ["testsrc=size=480x854:rate=24:duration=2", "smptebars=size=480x854:rate=24:duration=2",
                   "testsrc2=size=480x854:rate=24:duration=2"]
            subprocess.run(["ffmpeg", "-v", "error", "-y"] + sum([["-f", "lavfi", "-i", x] for x in src], []) +
                           ["-i", path + ".wav", "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]",
                            "-map", "3:a", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path], check=True)
        return path

    def test_cuts_are_counted_on_any_file_in_one_command(self):
        code, out = run_ve("cuts", self.cut_take(), "--json", "--sheet", os.path.join(self.d, "shots.cuts.jpg"))
        self.assertEqual(code, 0, out)
        got = json.loads(out)
        self.assertEqual((got["count"], got["shots"]), (2, 3))
        self.assertEqual([round(t) for t in got["times"]], [2, 4])
        from PIL import Image
        page = Image.open(got["sheet"][0])
        self.assertEqual(page.width, 2 * ve.SHEET_W)                       # before | after, a cut a row
        self.assertEqual(ve.measure_cuts(os.path.join(self.d, "room.mp4"))["count"], 0)   # one moving shot: no cut
        code, out = run_ve("cuts", self.cut_take())
        self.assertIn("shots.mp4: 2 cuts, 3 shots — at 2.00, 4.00 s", out)

    def test_the_check_counts_the_shots_against_the_scenario_and_shows_both_sides_of_each_cut(self):
        caps = [{"t": 0.0, "end": 6.0, "text": "He has no idea.", "kind": "plate"}]
        self.cut_take()
        for plan, status in ((3, "PASS"), (5, "WARN")):
            with self.subTest(plan=plan):
                spec = self.spec(f"shots-{plan}", picture=[{"take": "shots.mp4", "from": 0, "to": 6.0}], captions=caps,
                                 _handoff={"shots": plan, "cuts": [2.0, 4.0]})
                self.assertEqual(run_ve("render", spec)[0], 0)
                code, out = run_ve("check", spec)
                self.assertIn(f"{status}  shots as the scenario plans: 2 cuts, 3 shots at 2.00, 4.00 s; the take's hand-off "
                              f"and the pieces cut at 2.00, 4.00 s; the scenario plans {plan}", out)
                self.assertTrue(os.path.exists(os.path.join(self.d, f"shots-{plan}.cuts.jpg")), out)
        self.assertEqual(code, 0, out)                                    # a WARN: the user hears of it, the reel goes

    def soft_cut_take(self, size="480x854"):
        """Two plain grey shots joined at 2.0 s through four blended frames, as a blurred pass runs into the next shot:
        ffmpeg scdet scores the change about 8, under its threshold 10 (a MAGI-2 take's cut in a test reel: 9.55)."""
        path = os.path.join(self.d, f"soft-{size}.mp4")
        if not os.path.exists(path):
            wav(path + ".wav", band_noise(8, 4.0, 0.003))
            src = [f"color=c=0x646464:size={size}:rate=24:duration=2.2", f"color=c=0xC8C8C8:size={size}:rate=24:duration=2"]
            subprocess.run(["ffmpeg", "-v", "error", "-y"] + sum([["-f", "lavfi", "-i", x] for x in src], []) +
                           ["-i", path + ".wav", "-filter_complex",
                            "[0:v][1:v]xfade=transition=fade:duration=0.17:offset=2.0,format=yuv420p[v]", "-map", "[v]",
                            "-map", "2:a", "-c:a", "aac", "-shortest", path], check=True)
        return path

    def test_a_planned_cut_the_detector_misses_after_a_blur_is_confirmed_near_its_second(self):
        soft = self.soft_cut_take()
        alone = ve.measure_cuts(soft)                                      # the ruler of any video misses it …
        self.assertEqual(alone["count"], 0)
        self.assertNotIn("confirmed", alone)
        self.assertIn("soft-480x854.mp4: 0 cuts, 1 shots", run_ve("cuts", soft)[1])        # … and `ve cuts` says the same
        import style_card
        got = ve.measure_cuts(soft, [(2.08, ve.CONFIRM_WINDOW)])          # the plan expects it: its peak is looked for
        self.assertEqual((got["count"], [t for t, _ in got["confirmed"]]), (1, [2.04]))
        self.assertTrue(style_card.SCDET * ve.CONFIRM_SHARE <= got["confirmed"][0][1] < style_card.SCDET, got)
        self.assertEqual(ve.measure_cuts(soft, [(1.0, ve.CONFIRM_WINDOW)])["count"], 0)   # no change there: uncounted
        caps = [{"t": 0.0, "end": 4.0, "text": "He has no idea.", "kind": "plate"}]
        for cuts, status, said in (([2.08], "PASS", r"1 cuts, 2 shots at 2\.04 s \(2\.04 s confirmed, its peak [5-9]\.\d"),
                                   ([], "WARN", r"0 cuts, 1 shots; the scenario plans 2 — a flash")):
            with self.subTest(cuts=cuts):
                spec = self.spec(f"soft-{len(cuts)}", picture=[{"take": "soft-480x854.mp4", "from": 0, "to": 4.0}],
                                 captions=caps, _handoff={"shots": 2, "cuts": cuts})
                self.assertEqual(run_ve("render", spec)[0], 0)
                self.assertRegex(run_ve("check", spec)[1], f"{status}  shots as the scenario plans: {said}")
        # the folder handed over counts it too: «about-reel.txt» and plan-fields.json say 2 shots, as the scenario does
        d = os.path.join(self.d, "soft-final", "final")
        os.makedirs(os.path.join(self.d, "soft-final", "edit"))
        os.makedirs(d)
        json.dump({"_handoff": {"hook_code": "B2", "shots": 2, "cuts": [2.08], "opening": "Listen to this",
                                "post": {"brief": "b", "send_call": "Send this to Mom."}}},
                  open(os.path.join(self.d, "soft-final", "edit", "spec.json"), "w"))
        shutil.copy(self.soft_cut_take("1080x1920"), os.path.join(d, "reel.mp4"))
        for f in ("caption-instagram.txt", "caption-facebook.txt", "first-comment.txt", "reel.check.txt"):
            open(os.path.join(d, f), "w").write("READY\n")
        code, out = run_ve("final", d)
        self.assertEqual(code, 0, out)
        self.assertEqual(json.load(open(os.path.join(d, ve.PLAN_FIELDS)))["shots"], 2)
        self.assertIn("Shots in the reel: 2 — cut counter\n", open(os.path.join(d, ve.ABOUT), encoding="utf-8").read())

    def test_a_fade_to_black_is_one_cut_whatever_the_plan_says(self):
        # a cold review: a step down at 2.0 s, black by 2.6 s, the next shot at 2.8 s, 25 fps. sv's detector hands
        # over [2.0, 2.8]; the style card counts the fade once (2.6) and drops its edges. The step scored 16.4 — over the
        # detector's threshold, inside the fade's zone — and was «confirmed» as a second cut
        path = os.path.join(self.d, "fade-25.mp4")
        src = ["color=c=0xD0D0D0:size=480x854:rate=25:duration=2.0", "color=c=0xA0A0A0:size=480x854:rate=25:duration=0.8",
               "testsrc2=size=480x854:rate=25:duration=1.2"]
        subprocess.run(["ffmpeg", "-v", "error", "-y"] + sum([["-f", "lavfi", "-i", x] for x in src], []) +
                       ["-filter_complex", "[1:v]fade=t=out:st=0:d=0.6[b];[0:v][b][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]",
                        "-map", "[v]", path], check=True)
        self.assertEqual(ve.measure_cuts(path)["count"], 1)
        got = ve.measure_cuts(path, [(2.0, ve.CONFIRM_WINDOW), (2.8, ve.CONFIRM_WINDOW)])
        self.assertEqual((got["count"], got["confirmed"]), (1, []), got)

    def test_only_joins_that_change_the_picture_are_planned_cuts(self):
        # a freeze made of one take's repeated one-frame pieces gave 12 «cuts» (one test reel): only a join of two takes or of
        # one take's seconds over JOIN_JUMP apart is planned, and its second is exact — a window of JOIN_WINDOW
        freeze = [{"take": "room.mp4", "from": 1.0, "to": 1.0 + 1 / 24}] * 6
        spec = ve.load_spec(self.spec("freeze", picture=[{"take": "room.mp4", "from": 0, "to": 1.0}] + freeze +
                                      [{"take": "room.mp4", "from": 2.0, "to": 3.0}, {"take": "shots.mp4", "from": 0, "to": 1.0}],
                                      _handoff={"cuts": [0.5]}))
        self.assertEqual(ve.planned_cuts(spec), [(0.5, ve.CONFIRM_WINDOW), (1.25, ve.JOIN_WINDOW), (2.25, ve.JOIN_WINDOW)])
        half = ve.load_spec(self.spec("half", picture=[{"take": "room.mp4", "from": 0, "to": 2.17},      # a test reel:
                                                       {"take": "room.mp4", "from": 2.67, "to": 3.5}]))   # 0.4999… s cut out
        self.assertEqual(ve.planned_cuts(half), [(2.17, ve.JOIN_WINDOW)])

    def test_the_song_plays_to_the_end(self):
        # a test reel's song stopped at 20.4 s of a 26-s reel on its held «bad.», at full level: «it could have played on»,
        # the user said. A song whose file stops 1 s or more before the reel's end is a FAIL at intake and in
        # check; less is creative-director's rounding of the take: intake ends the reel with the song
        wav(os.path.join(self.d, "short.wav"), song(1, secs=3.2))
        songs = [{"file": "short.wav", "at": 0.5, "song_at": 1.0, "words": "a-words.json"}]
        early = self.spec("early", take_gain_db=-120, songs=songs)          # in at 0.5 s from its 1.0 s: out at 2.7 s of 4
        self.assertEqual(run_ve("render", early)[0], 0)
        self.assertIn("FAIL  the song plays to the end: the song stops at 2.70 s, the reel ends at 4.00 s — 1.3 s without "
                      "it: creative-director cuts the song to the reel's length", run_ve("check", early)[1])
        self.assertIsNone(ve.song_end(ve.load_spec(self.spec("to-end", songs=self.SONG))))
        near = self.spec("near", take_gain_db=-120, songs=[{**songs[0], "song_at": 0.0}])   # out at 3.7 s of 4: no FAIL,
        self.assertEqual(run_ve("render", near)[0], 0)                                    # but it breaks off there
        self.assertIn("WARN  the song plays to the end: the song stops at 3.70 s, 0.30 s before the end, and breaks off "
                      "there: set `end` to 3.6667 (intake drafts it so)", run_ve("check", near)[1])
        ends = self.spec("ends-with-it", take_gain_db=-120, songs=songs, end=2.7, fade_out=0.4,   # the reel ends with it
                         picture=[{"take": "room.mp4", "from": 0, "to": 2.7}],
                         captions=[{"t": 0.0, "end": 2.7, "text": "He has no idea.", "kind": "plate"}])
        self.assertIsNone(ve.song_end(ve.load_spec(ends)))
        self.assertEqual(run_ve("render", ends)[0], 0)
        self.assertIn("PASS  the song plays to the end: the song plays to 2.70 s", run_ve("check", ends)[1])
        reel = self.reel("reel-short")                                     # intake says it before the edit
        wav(os.path.join(reel, "song.wav"), song(1, secs=2.0))             # in at 0.4 s, out at 2.4 s of a 3.5-s reel
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the song stops at 2.40 s, the reel ends at 3.50 s — 1.1 s without it", out)
        self.assertIn("or seedance-video hands over a shorter `keep`", out)   # intake: no `end` to set in a spec yet
        self.assertNotIn("`end` at", out)
        reel = self.reel("reel-trim")                                      # the take rounded up past the song
        wav(os.path.join(reel, "song.wav"), song(1, secs=2.9))             # in at 0.4 s, out at 3.3 s of a 3.5-s take;
        code, out = run_ve("intake", reel)                                 # «la» sung to 2.7 s, before the closing fade
        self.assertEqual(code, 0, out)
        self.assertIn("end 3.2917 s: the reel ends with the song — the take's last 0.21 s of picture are dropped", out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(json.load(open(path))["end"], 3.2917)
        self.assertEqual(run_ve("render", path)[0], 0)
        out = run_ve("check", path)[1]
        self.assertIn("PASS  the song plays to the end: the song plays to 3.29 s", out)
        self.assertIn("PASS  the end does not cut a sung word", out)
        reel = self.reel("reel-held")                                      # a test reel's cut: its last word held to the
        wav(os.path.join(reel, "song.wav"), song(1, secs=2.6))             # file's end — out at 3.0 s, «la» to 2.7 s:
        code, out = run_ve("intake", reel)                                 # a reel ended with it would fade the word out
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the cut song ends on a sung word: la@2.4 sounds into the closing fade 2.60–3.00 s of a reel "
                      "ended with the song at 3.00 s, 0.50 s before the take's end — creative-director re-cuts the song "
                      "with a tail", out)
        self.assertNotIn("end 3 s:", out)

    def test_intake_holds_the_captions_to_the_reading_rules(self):
        # a test reel under these rules passed intake and failed its finished file on a hole at 20.86–22.0 s, a
        # line over 20 chars/s and a thought of 2.0 s for 2.3: the hand-off shows all of it before anything is rendered
        hook = {"t": 0, "end": 2.5, "text": "He has no idea.", "kind": "hook"}
        lyric = {"t": 2.5, "end": 3.5, "text": "♪ and on it goes", "kind": "lyric"}
        for name, caps, said in (
                ("hole", [{**hook, "end": 2.35}, {**lyric, "t": 2.65}], "none at 2.35–2.65 s"),
                ("three", [hook, lyric, {"t": 0, "end": 2.5, "text": "*hm* 😳", "kind": "thought"}], "more than 2 at once at 0.0, 0.8 s"),
                ("fast", [hook, {**lyric, "text": "♪ and on it goes around and around"}], "too fast to read, over 20 chars/s"),
                ("short", [{**hook, "end": 2.0}, {**lyric, "t": 2.0}], "shorter than reading it aloud + 1 s: «He has no idea.»")):
            with self.subTest(name=name):
                code, out = run_ve("intake", self.reel("reel-caps-" + name, cd={"captions": caps + self.LINE_CAPS}))
                self.assertEqual(code, 1, out)
                self.assertIn("FAIL  a caption on screen all the time: " + said, out)
                self.assertEqual(out.strip().splitlines()[-1], "NOT READY — 1 FAIL above")
        self.assertEqual(ve.caption_timing([{**hook, "kind": "plate"}, {**lyric, "kind": "karaoke"}], 3.5), [])
        self.assertEqual(ve.caption_timing([{**hook, "end": 2.7}, {**lyric, "t": 2.7}], 3.5), [])   # 16 chars in 0.8 s: 20

    def test_every_spoken_line_has_its_subtitle_the_opening_too(self):
        # the user: «when the girl says something at the start, there is no subtitle»
        hook = {"t": 0, "end": 2.5, "text": "He has no idea.", "kind": "hook"}
        lyric = {"t": 2.5, "end": 3.5, "text": "♪ and on it goes", "kind": "lyric"}
        reel = self.reel("reel-no-sub", cd={"captions": [hook, lyric, self.LINE_CAPS[1]]})
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the opening «Listen to this» at 0.00–0.40 s has no subtitle — no `line` or `bare` caption over "
                      "its seconds with its words — creative-director adds it to `captions`", out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  line «Listen to this» has its subtitle: the opening «Listen to this» at 0.00–0.40 s has no "
                      "subtitle — no `line` or `bare` caption over its seconds with its words — creative-director adds it to "
                      "`captions`", out)
        self.assertIn("PASS  line «Change it» has its subtitle: captions over its seconds carry its words", out)
        # a sample's style sets lines in `bare` (references/style-card.md): it counts when it says the line's words …
        bare = [{**c, "kind": "bare"} for c in self.LINE_CAPS]
        code, out = run_ve("intake", self.reel("reel-bare-sub", cd={"captions": [hook, lyric, *bare]}))
        self.assertEqual(code, 0, out)
        # … a sung line in `bare` lingering over the pause does not, nor a `line` caption with other words
        lingering = {"t": 0.0, "end": 0.75, "text": "♪ and on it goes", "kind": "bare"}
        other = {"t": 0.75, "end": 1.4, "text": "\"Turn it up\"", "kind": "line"}
        code, out = run_ve("intake", self.reel("reel-wrong-sub", cd={"captions": [hook, lyric, lingering, other]}))
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the opening «Listen to this» at 0.00–0.40 s has no subtitle", out)
        self.assertIn("FAIL  the hero's line «Change it» at 0.50–1.10 s: the `line` or `bare` captions over it lack the "
                      "words change — creative-director gives the caption the line's words", out)
        reel = self.reel("reel-subs")                                       # both subtitled: the draft keeps them as they came
        self.assertEqual(run_ve("intake", reel)[0], 0)
        path = os.path.join(reel, "edit", "spec.json")
        kept = [c for c in json.load(open(path))["captions"] if c["kind"] == "line"]
        self.assertEqual([(c["t"], c["text"]) for c in kept], [(0.0, "\"Listen to this\""), (0.8, "\"Change it\"")])
        spec = json.load(open(path))                                        # the spec loses one the hand-off has: said so
        json.dump({**spec, "captions": [c for c in spec["captions"] if "Listen" not in c["text"]]}, open(path, "w"))
        self.assertEqual(run_ve("render", path)[0], 0)
        out = run_ve("check", path)[1]
        self.assertIn("— the hand-off has it, the spec lost it: copy it back from handoff-cd.json\n", out)   # intake keeps
        # the hand-edited spec, so «`ve intake` again» would lead nowhere

    def test_a_subtitle_is_the_line_s_words_split_or_whole_never_sung(self):
        # a review: a subtitle split over two captions failed though the render advises splitting; a sung «♪» line
        # in `bare`, quotes, digits and accents fooled the rule. When the subtitle shows is a later change's
        ln, key = {"text": "Grandpa, we're going fifteen.", "t": 0.0, "end": 1.88}, "opening"
        def said(*caps):
            miss = ve.subtitle_problem(ln, key, [dict(zip(("t", "end", "text", "kind"), c)) for c in caps])
            return miss[1] if miss else None
        self.assertIsNone(said((0.0, 0.95, "\"Grandpa,", "line"), (0.95, 1.95, "we're going fifteen.\"", "line")))  # split
        self.assertIsNone(said((0.2, 1.95, "\"Grandpa, we're going fifteen.\"", "bare")))                           # bare
        self.assertIn("has no subtitle — no `line` or `bare` caption over its seconds",                # not over the line
                      said((1.9, 3.5, "\"Grandpa, we're going fifteen.\"", "line")))
        self.assertIn("has no subtitle — no `line` or `bare` caption over its seconds",
                      said((0.0, 1.95, "♪ grandpa, we're going fifteen", "bare")))                        # sung, not said
        self.assertIn("the `plate` caption with its words is no subtitle", said((0.0, 1.95, "Grandpa, we're going fifteen.", "plate")))
        self.assertIn("the `thought` caption with its words is no subtitle",
                      said((0.0, 1.95, "Grandpa, we're going fifteen.|😳", "thought")))
        self.assertIn("lack the words fifteen, going", said((0.0, 1.95, "\"Grandpa, we're\"", "line")))
        self.assertIsNone(said((0.0, 0.4, "\"Hm?\"", "line"), (0.1, 0.9, "\"Grandpa,", "line"),           # a foreign
                               (0.9, 1.95, "we're going fifteen.\"", "line")))                     # caption beside it
        for text in ("“Grandpa, we’re going 15.”", "‘Grandpa, weʼre going fifteen’", "'GRANDPA, we're going fifteen'"):
            with self.subTest(text=text):                                  # quotes, digits, apostrophes, case
                self.assertIsNone(said((0.0, 1.95, text, "line")))
        self.assertEqual(ve.norm_words("José, 21!"), ve.norm_words("Jose, twenty-one"))
        self.assertEqual(ve.norm_words("Send this to your sister."), ["send", "this", "to", "your", "sister"])
        same = {"_handoff": {"opening": "Wait.", "line": "Wait."}, "captions": [{"t": 0, "end": 1.9, "text": "Wait.", "kind": "line"}],
                "lines": [{"text": "Wait.", "t": 0.0, "end": 1.88}, {"text": "Wait.", "t": 21.54, "end": 22.5}]}
        (got, which, why), = ve.uncaptioned(same)                          # two lines with one text: the right one is named
        self.assertEqual((got["t"], which), (21.54, "line"))
        self.assertIn("the hero's line «Wait.» at 21.54–22.50 s has no subtitle", why)
    def knob_reel(self, name, level=None, voice=0.1, line_at=(3.3, 3.9), room=0.001, opening=(0.0, 0.4), enters=0.4):
        """A 4-s reel: the opening's voice at `opening`, the song in at `enters`, its knob (if any) turned up by `level`,
        and the hero's «Change it» at `line_at` over a room of rms `room`."""
        cd = {"opening": {"who": "Mom", "text": self.OPENING, "end": enters},
              "line": {"who": "Dad", "text": "Change it", "gap": [line_at[0] - 0.1, line_at[1] + 0.1]},
              "song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": enters,
                       **({"level": level} if level is not None else {})},
              "captions": [{"t": 0, "end": 4.0, "text": "He has no idea.", "kind": "hook"},
                           {"t": 0.0, "end": 0.9, "text": "\"Listen to this\"", "kind": "line"},
                           {"t": line_at[0], "end": line_at[1], "text": "\"Change it\"", "kind": "line"}]}
        reel = self.reel(name, cd=cd, sv={"keep": [[0.0, 4.0]],
                                          "opening_in_take": {"t": opening[0], "end": opening[1], "how": "measured"},
                                          "line_in_take": {"t": line_at[0], "end": line_at[1], "how": "measured"}})
        x = band_noise(8, 4.0, room)
        x[int(line_at[0] * SR):int(line_at[1] * SR)] += band_noise(9, line_at[1] - line_at[0], voice, (1000, 3000))
        pictured(os.path.join(reel, "take.mp4"), x, 4.0)
        return reel

    def test_the_song_level_rises_with_the_knob_and_has_one_owner(self):
        # the user: «when he turns the music up, it really must get louder»; the level used to be baked
        # into the music file by hand. creative-director's song.level, −10 dB until the knob at 1.5–2.0 s
        level = [[1.5, -10.0], [2.0, 0.0]]
        reels = {"flat": self.knob_reel("reel-knob-flat"), "knob": self.knob_reel("reel-knob", level)}
        paths, mixes = {}, {}
        for name, reel in reels.items():
            code, out = run_ve("intake", reel)
            self.assertEqual(code, 0, out)
            paths[name] = os.path.join(reel, "edit", "spec.json")
            self.assertNotIn("level", json.load(open(paths[name]))["songs"][0])   # one owner: never written into the spec
            self.assertEqual(run_ve("render", paths[name])[0], 0)
            mixes[name] = ve.pcm(os.path.join(reel, "edit", "reel-v1.mp4"))
        self.assertEqual(ve.load_spec(paths["knob"])["songs"][0]["level"], level)   # read from the hand-off each time
        k, f = mixes["knob"], mixes["flat"]
        off = self.level(k, 2.2, 2.9) - self.level(f, 2.2, 2.9)              # the two reels' constant gains differ
        self.assertAlmostEqual(self.level(k, 0.5, 1.4) - self.level(f, 0.5, 1.4) - off, -10.0, delta=1.0)   # before it
        self.assertAlmostEqual(self.level(k, 1.70, 1.80) - self.level(f, 1.70, 1.80) - off, -5.0, delta=1.5)   # the ramp
        # the line's ceiling is the music's median as cut: the quiet stretch before the knob does not hold it lower
        held, knob = (ve.line_levels(ve.load_spec(paths[name]))[1] for name in ("flat", "knob"))
        self.assertLess(held["gain_db"], 0, held)
        self.assertAlmostEqual(knob["gain_db"], held["gain_db"], delta=0.05)
        out = run_ve("check", paths["knob"])[1]
        for row in ("the song's level comes from the hand-off: song.level of handoff-cd.json", "line «Change it» audible",
                    "the song comes in on time and on sound"):
            self.assertIn(f"PASS  {row}", out)
        # a level written into the spec by hand: refused, as the line's seconds are; the same level copied is no edit
        spec = json.load(open(paths["knob"]))
        spec["songs"][0]["level"] = level
        json.dump(spec, open(paths["knob"], "w"))
        self.assertEqual(ve.load_spec(paths["knob"])["_level_owner"], [])
        spec["songs"][0]["level"] = [[1.5, -6.0], [2.0, 0.0]]
        json.dump(spec, open(paths["knob"], "w"))
        self.assertIn("FAIL  the song's level comes from the hand-off: song.wav level [[1.5, -6.0], [2.0, 0.0]], the "
                      "hand-off's song.level [[1.5, -10.0], [2.0, 0.0]]", run_ve("check", paths["knob"])[1])
        code, out = run_ve("render", paths["knob"])
        self.assertEqual(code, 1, out)

    def test_a_song_level_only_rises_and_never_brings_the_song_in_unheard(self):
        # a cold review: a level that ducks the song under the hero's line passed the project's «no dip» rule unseen
        # (spec-duck), and a song −24 dB at its entry came in under the room while «on sound» was judged as cut (spec-knob)
        for level, said in (([[1.0, 0.0], [1.5, -12.0], [2.5, -12.0], [3.0, 0.0]], "— the level only rises"),
                            ([[1.0, 3.0]], "— gains ≤ 0 dB"), ([2.0, -5.0], "— [[second of the reel, gain dB], …]")):
            with self.subTest(level=level):
                code, out = run_ve("intake", self.knob_reel("reel-bad-level", level))
                self.assertEqual(code, 1, out)
                self.assertIn(f"FAIL  creative-director song: level {level!r} {said}", out)
        reel = self.knob_reel("reel-knob-low", [[0.4, -24.0], [2.0, 0.0]])
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"FAIL  the song comes in at -\d+ dB as heard \(song.level -24 dB at 0.40 s\), under -40 dB — "
                              r"creative-director starts song.level higher")
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)
        self.assertRegex(run_ve("check", path)[1], r"FAIL  the song comes in on time and on sound: .* — the song comes in at "
                                                   r"-\d+ dB as heard")
        self.assertEqual(run_ve("intake", self.knob_reel("reel-knob-mid", [[0.4, -12.0], [2.0, 0.0]]))[0], 0)   # heard

    def test_the_song_level_is_heard_under_a_line_before_the_knob_and_against_the_room(self):
        # a review: a line before the knob stands over the music as heard (as cut, the same line got the flat
        # reel's gain), and the room the song must stand over at its entry is the take as rendered — with its take_quiet
        level = [[2.0, -10.0], [2.5, 0.0]]
        specs = []
        for name, lv in (("reel-before-flat", None), ("reel-before-knob", level)):
            reel = self.knob_reel(name, lv, voice=0.012, line_at=(1.0, 1.6))
            code, out = run_ve("intake", reel)
            self.assertEqual(code, 0, out)
            specs.append(ve.load_spec(os.path.join(reel, "edit", "spec.json")))
        a, b = (ve.line_levels(x)[1] for x in specs)
        self.assertGreater(a["gain_db"], 4, a)                              # the quiet line needs lifting over the song …
        self.assertLess(b["gain_db"], a["gain_db"] - 4, (a, b))             # … 10 dB less of it under the music as heard
        # a room louder than −40 dB: the song as heard must stand over it, not only over the floor
        reel = self.knob_reel("reel-loud-room", [[0.6, -6.0], [2.0, 0.0]], room=0.08, opening=(0.0, 0.2), enters=0.6)
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"FAIL  the song comes in at -\d+ dB as heard \(song.level -6 dB at 0.60 s\), under the take's "
                              r"own sound there, -\d+ dB")
        path = os.path.join(reel, "edit", "spec.json")                      # the editor quiets the room there: as rendered,
        spec = json.load(open(path))                                        # the room is under the song now
        json.dump({**spec, "take_quiet": [{"t": 0.3, "end": 2.0, "gain_db": -30}]}, open(path, "w"))
        self.assertIsNone(ve.song_entry_quiet(ve.load_spec(path)))
        self.assertEqual(run_ve("render", path)[0], 0)
        self.assertIn("PASS  the song comes in on time and on sound", run_ve("check", path)[1])

    def test_the_song_level_cannot_be_lost_or_malformed(self):
        for bad, said in (([[2.0, -5.0], [2.0, 0.0]], "its seconds rise point by point"),
                          ([[True, -5.0]], "[[second of the reel, gain dB], …]"), ([[1.0, False]], "[[second of the reel")):
            with self.subTest(bad=bad):
                self.assertIn(said, ve.level_problem(bad))
        reel = self.knob_reel("reel-copy", [[0.0, -10.0], [0.2, -10.0], [2.0, 0.0]])
        code, out = run_ve("intake", reel)                                  # a point before the song's entry does nothing
        self.assertEqual(code, 0, out)
        self.assertIn("WARN  song.level points at 0 s do nothing: the song comes in at 0.40 s", out)
        path = os.path.join(reel, "edit", "spec.json")
        shutil.copy(os.path.join(reel, "song.wav"), os.path.join(reel, "song-copy.wav"))   # the spec plays a copy:
        spec = json.load(open(path))                                                       # the knob would be lost
        json.dump({**spec, "songs": [{**spec["songs"][0], "file": "../song-copy.wav"}]}, open(path, "w"))
        self.assertIn("no song of the spec is that file", " ".join(ve.load_spec(path)["_level_owner"]))
        code, out = run_ve("render", path)
        self.assertEqual(code, 1, out)
        json.dump(spec, open(path, "w"))
        cd = json.load(open(os.path.join(reel, "handoff-cd.json")))        # only the level changes: the spec is kept, its
        cd["song"]["level"] = [[0.2, -8.0], [2.0, 0.0]]                    # caption edits too, and stands on the hand-off
        json.dump(cd, open(os.path.join(reel, "handoff-cd.json"), "w"))
        self.assertIn("spec.json kept", run_ve("intake", reel)[1])
        self.assertEqual(ve.load_spec(path)["songs"][0]["level"], [[0.2, -8.0], [2.0, 0.0]])
        self.assertEqual(run_ve("render", path)[0], 0)
        self.assertIn("PASS  the spec stands on the current hand-off", run_ve("check", path)[1])

    def test_intake_keeps_the_frame_rate_of_the_take(self):
        # MAGI-2 gives 25 fps, Seedance 24; drafted at 24, a 25-fps take lost a frame every second (once fixed by hand)
        for rate, want in (("25", 25), ("24", 24), ("30", 30), ("30000/1001", 24), ("50", 24)):
            path = os.path.join(self.d, f"rate-{rate.replace('/', '-')}.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate={rate}:duration=0.5",
                            "-pix_fmt", "yuv420p", path], check=True)
            self.assertEqual(ve.take_fps(path), want, rate)
            self.assertEqual(ve.take_fps(path, own=True), want if rate in ("24", "25", "30") else None)   # no fps row
        reel = self.reel("reel-25")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(self.d, "room.mp4"), "-r", "25", "-c:a", "copy",
                        os.path.join(reel, "take.mp4")], check=True)
        self.assertEqual(run_ve("intake", reel)[0], 0)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(json.load(open(path))["fps"], 25)
        self.assertEqual(run_ve("render", path)[0], 0)
        self.assertIn("PASS  the spec's fps is the take's: 25 fps", run_ve("check", path)[1])
        json.dump({**json.load(open(path)), "fps": 24}, open(path, "w"))   # a spec kept from before: 24 under 25 fails
        self.assertIn("FAIL  the spec's fps is the take's: 24 fps, the take plays at 25", run_ve("check", path)[1])

    def test_the_take_cuts_the_check_counts_by_are_the_current_hand_off(self):
        # `cuts_in_take` is a check input (the shots row): a hand-off whose cuts moved after intake fails the first row,
        # and a fresh intake keeps the spec with its cuts refreshed
        reel = self.reel("reel-cut-moved", sv={"cuts_in_take": [2.0]})
        self.assertEqual(run_ve("intake", reel)[0], 0)
        path = os.path.join(reel, "edit", "spec.json")
        sv = json.load(open(os.path.join(reel, "handoff-sv.json")))
        json.dump({**sv, "cuts_in_take": [2.5]}, open(os.path.join(reel, "handoff-sv.json"), "w"))
        self.assertEqual(run_ve("render", path)[0], 0)
        self.assertIn("FAIL  the spec stands on the current hand-off: the take's cuts_in_take are at [2.0] s of the reel, "
                      "the spec counts the shots by [1.5]", run_ve("check", path)[1])
        code, out = run_ve("intake", reel)
        self.assertIn("spec.json kept", out)
        self.assertEqual(json.load(open(path))["_handoff"]["cuts"], [2.0])
        self.assertIn("PASS  the spec stands on the current hand-off", run_ve("check", path)[1])

    def test_view_zooms_into_a_part_of_the_frame(self):
        out = os.path.join(self.d, "mouth.jpg")
        code, log = run_ve("view", os.path.join(self.d, "room.mp4"), "--from", "1.0", "--to", "2.0", "--every", "0.2",
                           "--crop", "0.3,0.2,0.7,0.5", "--width", "480", "--out", out)
        self.assertEqual(code, 0, log)
        self.assertIn("6 frames", log)
        from PIL import Image
        img = Image.open(out)
        self.assertEqual(img.width % 480, 0)                 # the crop is enlarged to the asked width …
        tile = round(480 * (0.3 * 854) / (0.4 * 480) / 2) * 2 + 22
        self.assertEqual(img.height % tile, 0, (img.size, tile))   # … in the crop's own shape, not the frame's

    def test_finish_makes_the_published_file_in_one_encode_and_leaves_only_it_and_its_check(self):
        spec = self.spec("pub", take_gain_db=-120, songs=self.SONG)
        out = os.path.join(self.d, "final", "reel.mp4")
        code, log = run_ve("finish", spec, "--out", out)
        self.assertEqual(code, 0, log)
        self.assertIn("PASS  file: h264 yuv420p 1080×1920", log)
        check = open(os.path.join(self.d, "final", "reel.check.txt")).read()
        self.assertEqual(check.strip().splitlines()[-1], "READY", check)
        self.assertIn("PASS  caption «He has no idea.»", check)        # drawn at 1080 and measured there
        self.assertEqual(sorted(os.listdir(os.path.join(self.d, "final"))), ["reel.check.txt", "reel.mp4"])
        self.assertFalse(os.path.exists(os.path.join(self.d, "finish")))   # no stages on the way: one encode
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", out, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
                              "gray", "-"], capture_output=True, check=True).stdout
        frame = np.frombuffer(raw, np.uint8).reshape(1920, 1080)
        self.assertGreater(frame[290:300, 500:580].mean(), 225)            # the plate's light box is on the 1080 picture

    def test_the_finish_takes_a_piece_from_its_own_size_and_does_not_denoise(self):
        # the user: «no plastic look». The finish had sent every piece through the draft's
        # 480×854 and a denoiser: a 1080p MAGI-2 take was published closer to its own 480p copy than to itself
        sizes = {"a.mp4": (1080, 1920), "b.mp4": (480, 854), "c.mp4": (1440, 2560), "d.mp4": (1080, 2000), "e.mp4": (720, 1280)}
        with mock.patch.object(ve, "frame_size", lambda path: sizes[path]):
            to = {k: ve.to_frame(k, 1080, 1920, True) for k in sizes}
            draft = ve.to_frame("a.mp4", 480, 854, False)
        self.assertEqual(to["a.mp4"], "crop=1080:1920,setsar=1")           # the size already: not scaled at all
        self.assertEqual(to["d.mp4"], "crop=1080:1920,setsar=1")           # another shape at that width: cropped only
        up = "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920"
        self.assertEqual(to["b.mp4"], up + ",unsharp=5:5:0.6:5:5:0.0,setsar=1")   # enlarged: lanczos, then a light unsharp
        self.assertEqual(to["e.mp4"], to["b.mp4"])
        self.assertEqual(to["c.mp4"], up + ",setsar=1")                    # made smaller: nothing to take back
        self.assertEqual(draft, "scale=480:854:force_original_aspect_ratio=increase,crop=480:854,setsar=1")   # as before
        for chain in to.values():
            self.assertNotIn("hqdn3d", chain)
            self.assertNotIn("480", chain)                                 # never through the draft's size
        # measured on a 1080×1920 take of fine still grain: the published frame is the take's, not its 480p copy's
        big = os.path.join(self.d, "big.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:size=1080x1920:rate=24:duration=1,"
                        "noise=alls=40:allf=u", "-i", os.path.join(self.d, "room.mp4.wav"), "-shortest", "-pix_fmt", "yuv420p",
                        "-crf", "10", "-c:a", "aac", big], check=True)
        spec = self.spec("big-pub", picture=[{"take": "big.mp4", "from": 0, "to": 1.0}],
                         captions=[{"t": 0.0, "end": 1.0, "text": "He has no idea.", "kind": "plate"}])
        out = os.path.join(self.d, "big-pub.mp4")

        def finished(spec, out):
            """render(final=True) → the picture's filter graph of the encode it ran."""
            real, cmds = ve.run, []
            with mock.patch.object(ve, "run", lambda cmd, *a, **k: (cmds.append(cmd), real(cmd, *a, **k))[1]):
                quiet(ve.render, ve.load_spec(spec), out, final=True)
            (graph,) = [c[c.index("-filter_complex") + 1] for c in cmds if "libx264" in c]
            return graph
        graph = finished(spec, out)                                         # the command that ran, not the helper alone
        self.assertIn("setpts=PTS-STARTPTS,crop=1080:1920,setsar=1[v0]", graph)
        self.assertNotIn("scale=", graph)
        small = finished(self.spec("small-pub"), os.path.join(self.d, "small-pub.mp4"))   # the 480×854 room take
        self.assertIn("setpts=PTS-STARTPTS," + up + ",unsharp=5:5:0.6:5:5:0.0,setsar=1[v0]", small)
        self.assertNotIn("hqdn3d", small)

        def frame(path, vf=None):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", path] + (["-vf", vf] if vf else []) +
                                 ["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
            return np.frombuffer(raw.stdout, np.uint8).reshape(1920, 1080)[1000:1800].astype(float)   # under the caption

        def psnr(a, b):
            return 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))
        made, own = frame(out), frame(big)
        through = frame(big, "scale=480:854,hqdn3d=1.5:1.5:3:3,scale=1080:1920:flags=lanczos,unsharp=5:5:0.6:5:5:0.0")
        self.assertGreater(psnr(made, own), 30, "the take's own grain is in the published frame")
        self.assertGreater(psnr(made, own), psnr(made, through) + 6)

    def test_the_finish_lays_the_phone_look_under_the_captions_when_the_spec_asks(self):
        # of two looks over a whole take beside the take itself the user chose the softer one with calmer colour and
        # grain over zoom with sharpening, and asked for it in every reel; Seedance takes were later left without it — take_look
        sizes = {"a.mp4": (1080, 1920), "b.mp4": (480, 854), "c.mp4": (1440, 2560)}
        with mock.patch.object(ve, "frame_size", lambda path: sizes[path]):
            first = {k: ve.look_graph({"look": "phone", "picture": [{"take": x} for x in k.split()]}, "[v]", 1080, 1920, 25)
                     for k in ("a.mp4", "b.mp4", "c.mp4", "a.mp4 b.mp4")}
        own, label = first["a.mp4"]
        self.assertEqual(label, "[look]")
        self.assertEqual(own[0], "[v]gblur=sigma=0.6,eq=saturation=0.86:contrast=0.96,format=yuv420p[lk]")
        self.assertEqual(first["c.mp4"][0], own)                           # made smaller: the model's sharpness is there
        colour_only = "[v]eq=saturation=0.86:contrast=0.96,format=yuv420p[lk]"
        self.assertEqual(first["b.mp4"][0][0], colour_only)                # an enlarged take is soft already
        self.assertEqual(first["a.mp4 b.mp4"][0][0], colour_only)          # … and so is a reel with one such piece
        self.assertIn("s=540x960:r=25,", own[1])                           # grain drawn at half the frame: two pixels wide
        self.assertIn("all_seed=1", own[1])                                # the same spec gives the same file
        self.assertEqual(own[2], "[lk][gr]blend=c0_mode=softlight:c0_opacity=0.55:shortest=1[look]")   # the luma alone
        self.assertNotIn("unsharp", "".join(own))                          # sharpening lost to it

        red = os.path.join(self.d, "red.mp4")                              # a flat strong colour: what the look changes shows
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0xB04030:size=1080x1920:rate=24:duration=1",
                        "-i", os.path.join(self.d, "room.mp4.wav"), "-shortest", "-pix_fmt", "yuv420p", "-crf", "10",
                        "-c:a", "aac", red], check=True)
        kw = dict(picture=[{"take": "red.mp4", "from": 0, "to": 1.0}],
                  captions=[{"t": 0.0, "end": 1.0, "text": "He has no idea.", "kind": "plate"}])

        def made(name, look=None, **how):
            """render → (the picture's filter graph of the encode it ran, the file)."""
            spec, out = self.spec(name, **kw, **({"look": look} if look else {})), os.path.join(self.d, name + ".mp4")
            real, cmds = ve.run, []
            with mock.patch.object(ve, "run", lambda cmd, *a, **k: (cmds.append(cmd), real(cmd, *a, **k))[1]):
                quiet(ve.render, ve.load_spec(spec), out, **how)
            (graph,) = [c[c.index("-filter_complex") + 1] for c in cmds if "libx264" in c]
            return graph, out
        graph, looked = made("look-pub", "phone", final=True)
        self.assertIn("concat=n=1:v=1:a=0[v];[v]gblur=sigma=0.6,eq=", graph)   # after the pieces are joined …
        self.assertIn("[look][2:v]overlay=", graph)                            # … and before the first caption is drawn
        plain_graph, plain = made("plain-pub", final=True)
        self.assertNotIn("blend", plain_graph)                             # no key: the take's own picture, as before
        self.assertNotIn("blend", made("look-draft", "phone")[0])          # the draft is never touched
        self.assertNotIn("blend", made("look-stage", "phone", final=True, notext=True)[0])   # a screen reel's clean stage
        staged = made("look-last", "phone", base=red)[0]                   # … its last one, the cartoon already on the TV
        self.assertIn("[0:v]gblur=sigma=0.6,eq=", staged)
        self.assertIn("[look][1:v]overlay=", staged)

        def planes(path):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", path, "-frames:v", "1", "-f", "rawvideo",
                                  "-pix_fmt", "yuv444p", "-"], capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(3, 1920, 1080).astype(float)
        a, b = planes(plain), planes(looked)
        under = (slice(1000, 1800), slice(None))                           # the picture under the caption
        colour = lambda f: np.abs(f[1:][(slice(None),) + under] - 128).mean()
        self.assertAlmostEqual(colour(b) / colour(a), 0.86, delta=0.04)    # the colour is calmer by the look's number
        # the grain is neutral: the picture keeps its level (ffmpeg before 5 built soft light from the grain plane)
        self.assertAlmostEqual(b[0][under].mean(), a[0][under].mean(), delta=4)
        self.assertLess(a[0][under].std(), 1.0)                            # the take is flat …
        self.assertGreater(b[0][under].std(), GRAIN_SEEN)                  # … the published picture has grain
        plate = (slice(290, 300), slice(500, 580))                         # the plate's light box: drawn over the look
        self.assertAlmostEqual(b[0][plate].mean(), a[0][plate].mean(), delta=0.5)   # the caption stays as light …
        self.assertLess(b[0][plate].std(), 0.5)                            # … and as clean

        with self.assertRaises(SystemExit) as e:
            quiet(ve.render, ve.load_spec(self.spec("look-film", look="film", **kw)), os.path.join(self.d, "look-film.mp4"),
                  final=True)
        self.assertIn("look is 'phone', or no key at all", str(e.exception.code))

    def reel(self, name, cd=None, sv=None):
        """A reel folder with both hand-offs, as creative-director and seedance-video leave them."""
        reel = os.path.join(self.d, name)
        os.makedirs(reel, exist_ok=True)
        for f in ("scenario.md", "gates.json", "prompt.txt"):
            open(os.path.join(reel, f), "w").write("x")
        shutil.copy(os.path.join(self.d, "room.mp4"), os.path.join(reel, "take.mp4"))
        shutil.copy(os.path.join(self.d, "a.wav"), os.path.join(reel, "song.wav"))
        # song seconds: it comes in at 0.4 s of the reel, so «la» is sung at 2.4 s, after the line
        json.dump({"words_timestamps": [{"word": "la", "start": 2.0, "end": 2.3}]}, open(os.path.join(reel, "song.json"), "w"))
        cd = {"_comment": "free", "scenario": "scenario.md", "hook_code": "D3",
              "opening": {"who": "Mom", "text": self.OPENING, "end": 0.4},
              "shots": [{"t": 0, "end": 3.5, "size": "MS", "angle": "eye level", "move": "locked-off", "event": "start"}],
              "song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 0.4},
              "take_seconds": 4, "line": {"who": "Dad", "text": "Change it", "gap": [0.0, 1.5]},
              "captions": [{"t": 0, "end": 2.5, "text": "He has no idea.", "kind": "hook", "where": "top, above the heads"},
                           {"t": 2.5, "end": 3.5, "text": "♪ and on it goes", "kind": "lyric", "where": "middle"},
                           *self.LINE_CAPS],
              "post": {"brief": "US adults", "send_call": None}, "spend_usd": {"lyrics": 0, "music": 0.15, "approval": "w-1"},
              **(cd or {})}
        sv = {"take": "take.mp4", "verdict": "keep", "keep": [[0.5, 4.0]], "gates": "gates.json", "prompt": "prompt.txt",
              "opening_in_take": {"t": 0.5, "end": 0.9, "how": "measured"},
              "line_in_take": {"t": 1.0, "end": 1.6, "how": "measured"}, "spend_usd": {"take": 3.09, "approval": "w-2"},
              **(sv or {})}
        json.dump(cd, open(os.path.join(reel, "handoff-cd.json"), "w"))
        json.dump(sv, open(os.path.join(reel, "handoff-sv.json"), "w"))
        return reel

    def test_intake_says_before_the_edit_whether_the_line_will_be_heard(self):
        # the hand-off is the first free moment the take's voice meets the song: a re-cut or a re-shoot is decided here
        reel = self.reel("reel-heard")
        said_take(os.path.join(reel, "take.mp4"), 0.03)
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"(?m)^line «Change it»: gain \+\d+\.\d dB — voice \+\d+\.\d dB over the music in 1–4 kHz$")
        reel = self.reel("reel-loud-pause")                                 # a pause loud for this voice, the voice still
        said_take(os.path.join(reel, "take.mp4"), 0.03)                     # over it: a warning, not a stop — the music
        shutil.copy(os.path.join(self.d, "bright.wav"), os.path.join(reel, "song.wav"))   # stays level
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"(?m)^line «Change it»: .*; WARN under \+6: the music does not dip under a line")
        self.assertEqual(out.strip().splitlines()[-1], "READY for step 2")
        reel = self.reel("reel-lost")                                       # the voice under the music: decided here,
        said_take(os.path.join(reel, "take.mp4"), 0.03, band=(200, 900))    # before the edit — a re-cut or a re-shoot
        shutil.copy(os.path.join(self.d, "bright.wav"), os.path.join(reel, "song.wav"))
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"(?m)^FAIL  line «Change it»: .* voice -\d+\.\d dB .* — the voice is under the music")
        self.assertEqual(out.strip().splitlines()[-1], "NOT READY — the line will not be heard")
        reel = self.reel("reel-mute")                                       # no voice where the hand-off says the line is
        pictured(os.path.join(reel, "take.mp4"), np.zeros(int(4.0 * SR)), 4.0)
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertRegex(out, r"(?m)^FAIL  line «Change it»: no voice in the takes' sound there .* `sv handoff … --line-at T0-T1`")
        self.assertEqual(out.strip().splitlines()[-1], "NOT READY — the line will not be heard")

    def test_a_reel_may_open_with_the_song_and_no_spoken_line(self):
        # a project decision: two starts by the project's profile — a spoken line and then the song, or the song from
        # the first frame (the hits' start); `opening: null` is the second, said by the scenario and not forgotten
        caps = [{"t": 0, "end": 2.5, "text": "He has no idea.", "kind": "hook"},
                {"t": 0.5, "end": 1.4, "text": "\"Change it\"", "kind": "line"},
                {"t": 2.5, "end": 3.5, "text": "♪ and on it goes", "kind": "lyric"}]

        def reel(name, at):
            r = self.reel(name, cd={"opening": None, "captions": caps,
                                    "song": {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": at}})
            sv = json.load(open(os.path.join(r, "handoff-sv.json")))
            sv.pop("opening_in_take")
            json.dump(sv, open(os.path.join(r, "handoff-sv.json"), "w"))
            return r
        late = reel("reel-song-late", 3.0)                                  # no line and the song at 3 s: an empty start
        code, out = run_ve("intake", late)
        self.assertEqual(code, 1, out)
        self.assertIn("enters_at 3.0 s and `opening` is null — a reel without an opening line opens with the song, by 0.5 s", out)
        first = reel("reel-song-first", 0.0)
        said_take(os.path.join(first, "take.mp4"), 0.03)
        code, out = run_ve("intake", first)
        self.assertEqual(code, 0, out)
        path = os.path.join(first, "edit", "spec.json")
        spec = json.load(open(path))
        self.assertEqual(([ln["text"] for ln in spec["lines"]], spec["_handoff"]["opening"]), (["Change it"], None))
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertNotIn("a voice in the first", out)                       # that row is the opening line's
        self.assertIn("PASS  the song comes in on time and on sound: first song at 0.00 s (the hand-off: enters_at 0.00 s)", out)
        self.assertIn("PASS  sound from the first frame, no silence", out)
        self.assertIn("\n0 FAIL, 1 WARN\nREADY", out)                      # the WARN: this fixture has no ending call
        self.assertEqual(code, 0, out)

    def test_a_song_started_by_a_touch_comes_in_after_it(self):
        # the user: a song started by a touch is better with half a second to a second of delay, and only then the song.
        # The voice ends at 1.0 s, the touch follows, the song at 2.4 s: 1.4 s after the voice
        def reel(name, cue):
            song = {"file": "song.wav", "words": "song.json", "song_at": 0, "enters_at": 2.4, **cue}
            r = self.speech_reel(name, pause=(0.5, 0.5), opening={"who": "Mom", "text": self.OPENING, "end": 2.4}, song=song)
            sv = json.load(open(os.path.join(r, "handoff-sv.json")))
            json.dump({**sv, "opening_in_take": {"t": 0.0, "end": 1.0, "how": "measured"}},
                      open(os.path.join(r, "handoff-sv.json"), "w"))
            x = band_noise(8, 5.0, 0.01)                                    # the room all along, the voice 0–1 s
            x[:SR] += band_noise(9, 1.0, 0.03, (300, 3000))
            pictured(os.path.join(r, "take.mp4"), x, 5.0)
            return r
        code, out = run_ve("intake", reel("reel-no-cue", {}))               # no touch: the half-second of before
        self.assertEqual(code, 1, out)
        self.assertIn("1.40 s with no voice and no song (it comes in within 0.5 s after it)", out)
        touched = reel("reel-cue", {"cue": 1.6})                            # the touch at 1.6 s, the song 0.8 s later
        code, out = run_ve("intake", touched)
        self.assertEqual(code, 0, out)
        path = os.path.join(touched, "edit", "spec.json")
        self.assertEqual(json.load(open(path))["_handoff"]["cue"], 1.6)
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn("PASS  the song comes in on time and on sound: first song at 2.40 s", out)
        self.assertEqual(code, 0, out)
        spec = {"songs": [{"at": 2.4}], "fps": 24, "lines": [{"text": self.OPENING, "t": 0.0, "end": 0.85}],
                "_handoff": {"opening": self.OPENING, "enters_at": 2.4, "cue": 1.6}}
        self.assertIn("1.55 s with no voice and no song (it comes in within 1.5 s after it, the touch that starts it "
                      "between them)", ve.song_entry_problem(spec))         # the line, the touch, the song: 1.5 s at most
        self.assertIn("creative-director moves the touch (song.cue) and with it song.enters_at, 0.5–1 s after the touch",
                      ve.song_entry_problem(spec))                          # not «to where the voice ends»: that is the
        self.assertNotIn("where the voice ends", ve.song_entry_problem(spec))   # rule of a song without a touch
        spec["lines"][0]["end"] = 0.9
        self.assertIsNone(ve.song_entry_problem(spec))

    def test_road_notes_of_the_first_live_reel(self):
        """The first live reel and its review: the room take under a cartoon on its TV has no opening
        line; the hum filter is Seedance's; a line said off its second gets the shift of the song that fixes it."""
        tv = self.reel("reel-tv", cd={"opening": None, "line": None})
        cd, sv = (json.load(open(os.path.join(tv, f"handoff-{k}.json"))) for k in ("cd", "sv"))
        for k in ("opening_in_take", "line_in_take"):
            sv.pop(k)
        shutil.copy(os.path.join(self.d, "room.mp4"), os.path.join(tv, "cartoon.mp4"))      # a real video
        json.dump(sv, open(os.path.join(tv, "handoff-sv.json"), "w"))
        json.dump({k: v for k, v in cd.items() if k != "opening"}, open(os.path.join(tv, "handoff-cd.json"), "w"))
        self.assertIn("creative-director: no `opening`", run_ve("intake", tv)[1])        # a live take says how it opens
        json.dump(cd, open(os.path.join(tv, "handoff-cd.json"), "w"))
        json.dump({**sv, "cartoon": "cartoon.mp4"}, open(os.path.join(tv, "handoff-sv.json"), "w"))
        code, out = run_ve("intake", tv)                                    # the room under a TV cartoon has none
        self.assertEqual(code, 0, out)
        spec = json.load(open(os.path.join(tv, "edit", "spec.json")))
        self.assertEqual((spec["_handoff"]["opening"], spec["screen"]["cartoon"]), (None, "../cartoon.mp4"))
        # the take's sound: Seedance's hum is cut, another model's room sound is not (MAGI-2 went silent at 300 Hz)
        self.assertEqual(ve.take_highpass({"spend_usd": {"take": 3.0}}), ve.TAKE_HIGHPASS)     # an older hand-off
        self.assertEqual(ve.take_highpass({"spend_usd": {"model": "bytedance/seedance-2.5-flash"}}), ve.TAKE_HIGHPASS)
        self.assertEqual(ve.take_highpass({"spend_usd": {"model": "sand/magi-2/image-to-video"}}), 0)
        reel = self.reel("reel-magi", sv={"spend_usd": {"take": 1.6, "model": "sand/magi-2/image-to-video"}})
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertIn("look: phone — the finish lays the phone-video look", out)
        magi = json.load(open(os.path.join(reel, "edit", "spec.json")))
        self.assertEqual(magi["take_highpass_hz"], 0)
        # … and the picture: another model's take is finished as a phone video, a Seedance one as it is — the user saw
        # the look on both and kept it on the MAGI-2 reel only
        self.assertEqual([ve.take_look({"spend_usd": s}) for s in ({"take": 3.0}, {"model": "bytedance/seedance-2.5-flash"},
                                                                   {"model": "sand/magi-2/image-to-video"})],
                         [None, None, "phone"])
        self.assertEqual(magi["look"], "phone")
        self.assertNotIn("the kept spec has", run_ve("intake", reel)[1])             # kept with its look: nothing to say
        json.dump({k: v for k, v in magi.items() if k != "look"}, open(os.path.join(reel, "edit", "spec.json"), "w"))
        self.assertIn("the kept spec has no `look`", run_ve("intake", reel)[1])      # drafted before it, or taken out
        # «Always in front.» said at 10.55–11.55 s; the song's pause between lines at 10.53–11.57 of the reel after the
        # window was moved by +0.35 s by hand — the script names that move
        words = os.path.join(self.d, "mac-words.json")
        json.dump({"words": [{"w": "front,", "start": 7.2, "end": 8.08}, {"w": "the", "start": 9.12, "end": 9.3}]},
                  open(words, "w"))
        spec = {"songs": [{"at": 2.8, "song_at": 0, "words": words}], "end": 19.65}
        move, other, g0, g1 = ve.pause_shift(spec, 10.55, 11.55)
        self.assertEqual((move, other), (0.33, 0.37))                 # the hand moved it 0.35 s
        self.assertAlmostEqual(g0, 10.88)
        self.assertIn("moved by +0.33 s", ve.over_song(["the@11.9"], ve.pause_shift(spec, 10.55, 11.55)))
        self.assertIsNone(ve.pause_shift(spec, 10.0, 12.0))           # no pause of the song is that long
        self.assertEqual(ve.pause_shift(spec, 10.546, 11.5)[0], 0.34)    # 0.334 rounds away from zero, not to 0.33
        self.assertIsNone(ve.pause_shift(spec, 10.9, 11.5))             # the line already sits in the pause
        # end to end: the FAIL of intake and of check carries the move, the opening's does not (its fix is enters_at)
        reel = self.reel("reel-shift")
        json.dump({"words_timestamps": [{"word": "la", "start": 0.2, "end": 0.5}, {"word": "lo", "start": 1.6, "end": 1.8}]},
                  open(os.path.join(reel, "song.json"), "w"))       # «la» at 0.6–0.9 s of the reel, under the line 0.5–1.1
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertIn("line «Change it» at 0.50–1.10 s of the reel: FAIL  sung under it: la@0.6", out)
        self.assertIn("comes under the line with the song's cut window moved by +0.40 s (any of +0.40…+0.90)", out)
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertRegex(out, r"FAIL  line «Change it» in the song's pause: sung under it: la@0\.6 .* moved by \+0\.40 s")
        spec = ve.load_spec(path)
        self.assertIsNone(ve.line_shift(spec, ve.opening_line(spec)))
        self.assertEqual(ve.take_highpass({"spend_usd": {"model": "ByteDance/Seedance-2.5"}}), ve.TAKE_HIGHPASS)

    def test_intake_drafts_the_spec_from_both_hand_offs_and_names_what_is_missing(self):
        reel = self.reel("reel", sv={"verdict": "reroll"})
        code, out = run_ve("intake", reel)
        self.assertNotEqual(code, 0)
        self.assertIn("verdict 'reroll'", out)          # named in words, not guessed
        reel = self.reel("reel")
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertEqual(out.strip().splitlines()[-1], "READY for step 2")
        spec = json.load(open(os.path.join(reel, "edit", "spec.json")))
        self.assertNotIn("look", spec)                  # a Seedance take is finished as it is (the user's choice)
        self.assertIn("no look: a Seedance take is finished as it is", out)
        self.assertNotIn("the kept spec has", run_ve("intake", reel)[1])             # … and kept so without a word
        json.dump({**spec, "look": "phone"}, open(os.path.join(reel, "edit", "spec.json"), "w"))   # drafted before that day
        self.assertIn("the kept spec has `look` over a Seedance take", run_ve("intake", reel)[1])
        json.dump(spec, open(os.path.join(reel, "edit", "spec.json"), "w"))
        self.assertEqual(spec["lines"], [{"text": self.OPENING}, {"text": "Change it"}])   # their seconds are the hand-off's
        self.assertEqual(spec["songs"], [{"file": "../song.wav", "at": 0.4, "song_at": 0, "words": "../song.json"}])
        self.assertEqual({k: spec["_handoff"][k] for k in ("hook_code", "shots", "opening", "enters_at", "cuts")},
                         {"hook_code": "D3", "shots": 1, "opening": self.OPENING, "enters_at": 0.4, "cuts": []})
        self.assertEqual(spec["captions"], [{"t": 0, "end": 2.5, "text": "He has no idea.", "kind": "plate"},   # no head under
                                            {"t": 2.5, "end": 3.5, "text": "♪ and on it goes", "kind": "karaoke"},  # it: no y
                                            *self.LINE_CAPS])                    # the opening's subtitle is kept as it came
        self.assertEqual(spec["_handoff"]["spend_usd"]["seedance-video"], {"take": 3.09, "approval": "w-2"})
        self.assertEqual(spec["take_highpass_hz"], ve.TAKE_HIGHPASS)                    # Seedance's hum, set by the script
        opening, line = ve.load_spec(os.path.join(reel, "edit", "spec.json"))["lines"]  # the draft is a valid spec
        self.assertEqual((line["t"], line["end"]), (0.5, 1.1))                           # take 1.0 s − kept from 0.5
        self.assertEqual((opening["t"], opening["end"]), (0.0, 0.4))                     # the opening from the reel's 0

    # ---- the line's seconds have one owner, the take's hand-off; the spec stands on the hand-off it was drafted from

    def died(self, *args):
        """→ the words ve stopped with."""
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            ve.main(list(args))
        return str(cm.exception.code)

    def test_line_owner_intake_knows_how_the_line_was_found(self):
        reel = self.reel("reel-old-sv", sv={"line_in_take": {"t": 1.0, "end": 1.6}})   # handed off before `how`
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  seedance-video: `line_in_take` {'t': 1.0, 'end': 1.6} has no `how` (measured or manual) — "
                      "it was handed off before the line was measured in the take: run `sv handoff` again", out)
        self.assertFalse(os.path.exists(os.path.join(reel, "edit", "spec.json")))
        for how in ("measured", "manual"):
            with self.subTest(how=how):
                code, out = run_ve("intake", self.reel(f"reel-{how}", sv={"line_in_take": {"t": 1.0, "end": 1.6,
                                                                                          "how": how}}))
                self.assertEqual(code, 0, out)
        for name, cd in (("reel-no-line", {}), ("reel-null-line", {"line": None})):   # a reel without a line passes
            with self.subTest(name=name):
                reel = self.reel(name, cd=cd)
                hand = json.load(open(os.path.join(reel, "handoff-cd.json")))
                hand.pop("line") if not cd else None
                json.dump(hand, open(os.path.join(reel, "handoff-cd.json"), "w"))
                sv = json.load(open(os.path.join(reel, "handoff-sv.json")))
                sv.pop("line_in_take")
                json.dump(sv, open(os.path.join(reel, "handoff-sv.json"), "w"))
                code, out = run_ve("intake", reel)
                self.assertEqual(code, 0, out)
                self.assertEqual(out.strip().splitlines()[-1], "READY for step 2")
                self.assertEqual(json.load(open(os.path.join(reel, "edit", "spec.json")))["lines"], [{"text": self.OPENING}])

    def test_line_owner_render_and_check_take_the_line_from_the_hand_off(self):
        reel = self.reel("reel-owned")
        self.assertEqual(run_ve("intake", reel)[0], 0)
        path = os.path.join(reel, "edit", "spec.json")
        ln = ve.load_spec(path)["lines"][1]
        self.assertEqual((ln["t"], ln["end"]), (0.5, 1.1))                  # take 1.0–1.6 through keep from 0.5
        code, out = run_ve("render", path)
        self.assertEqual(code, 0, out)
        self.assertIn("line «Change it»: ", out)
        code, out = run_ve("check", path)
        self.assertIn("PASS  the line's seconds come from the hand-off: opening_in_take / line_in_take of handoff-sv.json "
                      "through its keep", out)
        spec = json.load(open(path))
        for t, end, status in ((0.53, 1.12, "PASS"), (0.9, 1.5, "FAIL")):      # a hand edit of the line's seconds
            with self.subTest(t=t):
                spec["lines"] = [{"text": self.OPENING}, {"text": "Change it", "t": t, "end": end}]
                json.dump(spec, open(path, "w"))
                code, out = run_ve("check", path)
                self.assertIn(f"{status}  the line's seconds come from the hand-off", out)
                if status == "FAIL":
                    self.assertIn("the spec says 0.90–1.50 s, the take's hand-off 0.50–1.10 s — the hand-off owns these "
                                  "seconds (line_in_take): seedance-video `sv handoff … --line-at T0-T1`", out)
                    self.assertIn("the hand-off owns these seconds", self.died("render", path))
                    self.assertEqual((ve.load_spec(path)["lines"][1]["t"]), 0.5)   # what is used is the hand-off's
                else:
                    self.assertEqual(run_ve("render", path)[0], 0)

    def test_line_owner_no_seconds_from_the_hand_off_names_the_hand_off(self):
        # line_in_take outside keep: intake stops naming the hand-off and --line-at, not «needs text, t and end»
        said = self.died("intake", self.reel("reel-cut-out", sv={"line_in_take": {"t": 0.2, "end": 0.4, "how": "measured"}}))
        self.assertIn("FAIL  the line's seconds come from the hand-off: the line's voice 0.2–0.4 s of the take is outside "
                      "the kept seconds [(0.5, 4.0)] — seedance-video `sv handoff … --line-at T0-T1`", said)
        self.assertNotIn("needs text, t and end", said)
        # line_in_take gone from handoff-sv.json after intake: render and check stop the same way
        reel = self.reel("reel-gone")
        self.assertEqual(run_ve("intake", reel)[0], 0)
        sv = json.load(open(os.path.join(reel, "handoff-sv.json")))
        sv.pop("line_in_take")
        json.dump(sv, open(os.path.join(reel, "handoff-sv.json"), "w"))
        for cmd in ("render", "check"):
            with self.subTest(cmd=cmd):
                said = self.died(cmd, os.path.join(reel, "edit", "spec.json"))
                self.assertIn("FAIL  the line's seconds come from the hand-off: the line «Change it»: its seconds come "
                              "from the take's hand-off", said)
                self.assertIn("`sv handoff … --line-at T0-T1`", said)

    def test_line_owner_a_one_off_spec_without_hand_off_files_skips_the_mark(self):
        rep = ve.Report()
        lone = os.path.join(tempfile.mkdtemp(), "edit")                     # operations.md: no hand-off beside
        os.makedirs(lone)
        with contextlib.redirect_stdout(io.StringIO()):
            ve.handoff_row(rep, {"_dir": lone})
            ve.handoff_row(rep, {"_dir": self.d})                           # hand-off files beside, no mark
        self.assertEqual([r[0] for r in rep.rows], ["SKIP", "FAIL"])

    def test_line_owner_intake_and_check_judge_the_line_by_the_sung_words(self):
        # the line outside the gap creative-director cut, and no word sung under it: the gap does not stop it
        reel = self.reel("reel-gap", cd={"line": {"who": "Dad", "text": "Change it", "gap": [2.5, 3.5]}})
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertIn("line «Change it» at 0.50–1.10 s of the reel: no sung word under it", out)
        # inside its gap, and a word is sung under it: one FAIL, both ways out named
        reel = self.reel("reel-sung", cd={"line": {"who": "Dad", "text": "Change it", "gap": [0.0, 1.5]}})
        json.dump({"words_timestamps": [{"word": "la", "start": 0.3, "end": 0.5}]}, open(os.path.join(reel, "song.json"), "w"))
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 1, out)
        both = ("sung under it: la@0.7 — if the line's seconds are wrong: seedance-video `sv handoff … --line-at T0-T1`; "
                "if the voice really is over sung words: creative-director step 5 (a shorter line or a re-cut of the "
                "pause), then `ve intake`")
        self.assertIn(f"line «Change it» at 0.50–1.10 s of the reel: FAIL  {both}", out)
        self.assertEqual(out.strip().splitlines()[-1], "NOT READY — the line is over sung words")
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn(f"FAIL  line «Change it» in the song's pause: {both}", out)

    def test_line_owner_the_spec_stands_on_its_hand_off(self):
        reel = self.reel("reel-sha")
        edit, path = os.path.join(reel, "edit"), os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("intake", reel)[0], 0)
        self.assertRegex(json.load(open(path))["_handoff"]["sha256"], r"^[0-9a-f]{16}$")
        spec = json.load(open(path))
        json.dump({**spec, "fade_out": 1.0}, open(path, "w"))               # a hand tweak of step 2
        code, out = run_ve("intake", reel)                                  # the same hand-off: kept, tweak and all
        self.assertIn("spec.json kept", out)
        self.assertEqual(json.load(open(path))["fade_out"], 1.0)
        self.assertEqual(sorted(os.listdir(edit)), ["spec.json"])
        cd = json.load(open(os.path.join(reel, "handoff-cd.json")))         # a re-cut moves a caption
        cd["captions"][1] = {**cd["captions"][1], "t": 2.7}
        cd["captions"][0]["end"] = 2.7
        json.dump(cd, open(os.path.join(reel, "handoff-cd.json"), "w"))
        code, out = run_ve("intake", reel)
        self.assertEqual(code, 0, out)
        self.assertIn("kept as spec.old-1.json, a fresh spec written", out)
        self.assertIn("  caption «He has no idea.» 0–2.5 s → 0–2.7 s", out)    # computed before the rename
        self.assertIn("  caption «♪ and on it goes» 2.5–3.5 s → 2.7–3.5 s", out)
        self.assertIn("fade_out", out)                                      # what was set by hand is named
        self.assertEqual(json.load(open(os.path.join(edit, "spec.old-1.json")))["fade_out"], 1.0)
        self.assertNotIn("fade_out", json.load(open(path)))
        with open(os.path.join(reel, "song.json"), "a") as f:               # cut_song.py rewrites the words in place
            f.write(" ")
        code, out = run_ve("intake", reel)
        self.assertIn("kept as spec.old-2.json", out)
        self.assertIn("changed in place", out)
        # the parts that shape the spec are all in the mark
        cd, sv = (json.load(open(os.path.join(reel, f"handoff-{k}.json"))) for k in ("cd", "sv"))
        from pathlib import Path
        base = ve.handoff_sum(cd, sv, Path(reel))
        for what, c2, s2 in (("captions", {**cd, "captions": cd["captions"][:1]}, sv),
                             ("line", {**cd, "line": {**cd["line"], "text": "Turn it"}}, sv),
                             ("song", {**cd, "song": {**cd["song"], "file": "take.mp4"}}, sv),
                             ("words file", {**cd, "song": {**cd["song"], "words": "gates.json"}}, sv),
                             ("take", cd, {**sv, "take": "song.wav"}), ("keep", cd, {**sv, "keep": [[0.4, 4.0]]}),
                             ("line_in_take", cd, {**sv, "line_in_take": {**sv["line_in_take"], "t": 1.1}}),
                             ("cartoon", cd, {**sv, "cartoon": "take.mp4"}),
                             ("opening", {**cd, "opening": {**cd["opening"], "text": "Hear this"}}, sv),
                             ("enters_at", {**cd, "song": {**cd["song"], "enters_at": 0.5}}, sv),
                             ("opening_in_take", cd, {**sv, "opening_in_take": {**sv["opening_in_take"], "t": 0.6}})):
            with self.subTest(what=what):
                self.assertNotEqual(ve.handoff_sum(c2, s2, Path(reel)), base)
        self.assertEqual(ve.handoff_sum({**cd, "post": {"brief": "x"}}, {**sv, "spend_usd": {}}, Path(reel)), base)

    def test_line_owner_check_and_finish_fail_without_the_current_mark(self):
        reel = self.reel("reel-mark")
        path = os.path.join(reel, "edit", "spec.json")
        self.assertEqual(run_ve("intake", reel)[0], 0)
        self.assertEqual(run_ve("render", path)[0], 0)
        code, out = run_ve("check", path)
        self.assertIn("PASS  the spec stands on the current hand-off", out)
        spec = json.load(open(path))
        json.dump({**spec, "_handoff": {k: v for k, v in spec["_handoff"].items() if k != "sha256"}}, open(path, "w"))
        code, out = run_ve("check", path)                                   # no mark: FAIL, never SKIP
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the spec stands on the current hand-off: the spec has no `_handoff.sha256` (written by hand, "
                      "or drafted before this check) — `ve intake` again", out)
        self.assertNotIn("SKIP", out)
        code, out = run_ve("finish", path, "--out", os.path.join(reel, "final", "reel.mp4"))
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the spec stands on the current hand-off", out)
        json.dump(spec, open(path, "w"))                                    # the mark back, the hand-off changed after it
        cd = json.load(open(os.path.join(reel, "handoff-cd.json")))
        json.dump({**cd, "captions": cd["captions"][:1]}, open(os.path.join(reel, "handoff-cd.json"), "w"))
        code, out = run_ve("check", path)
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL  the spec stands on the current hand-off: the hand-off changed since intake (captions, line, "
                      "song, words, take or cartoon) — `ve intake` again", out)

    def test_the_drafted_highpass_cuts_a_hum_under_the_take(self):
        t = np.arange(int(4.0 * SR)) / SR
        x = 0.05 * np.sin(2 * np.pi * 100 * t) + band_noise(8, 4.0, 0.001)              # a low hum all the take
        x[int(1.0 * SR):int(1.6 * SR)] += band_noise(9, 0.6, 0.05, (1000, 3000))       # and the line
        pictured(os.path.join(self.d, "hum.mp4"), x, 4.0)
        from scipy.signal import butter, sosfiltfilt
        low = butter(4, [60 / (ve.SR / 2), 150 / (ve.SR / 2)], "band", output="sos")
        hum_over_line = []
        for hz in (0, ve.TAKE_HIGHPASS):
            spec = self.spec(f"hum-{hz}", picture=[{"take": "hum.mp4", "from": 0, "to": 4.0}], take_highpass_hz=hz)
            self.assertEqual(run_ve("render", spec)[0], 0)
            mix = ve.pcm(os.path.join(self.d, f"hum-{hz}.mp4"))
            hum = ve.db(ve.rms(sosfiltfilt(low, mix)[int(2.5 * ve.SR):int(3.5 * ve.SR)]))
            hum_over_line.append(hum - self.level(ve.speech_band(mix), 1.1, 1.5))
        self.assertLess(hum_over_line[1], hum_over_line[0] - 15, hum_over_line)

    def test_intake_names_a_field_it_does_not_know(self):
        reel = self.reel("reel-unknown", cd={"mood": "warm", "captions": [
            {"t": 0, "end": 3.5, "text": "He has no idea.", "kind": "hook", "colour": "red"}]}, sv={"notes": "take two"})
        code, out = run_ve("intake", reel)
        self.assertNotEqual(code, 0)
        self.assertIn("FAIL  creative-director: unknown field captions[].colour — ", out)
        self.assertIn("FAIL  creative-director: unknown field mood — ", out)
        self.assertIn("FAIL  seedance-video: unknown field notes — ", out)
        self.assertFalse(os.path.exists(os.path.join(reel, "edit", "spec.json")))       # nothing is drafted from it

    def test_intake_places_a_top_caption_just_above_the_highest_head(self):
        def placed(name, of):
            reel = self.reel(name)
            with faces(of):
                code, out = run_ve("intake", reel)
            self.assertEqual(code, 0, out)
            spec = ve.load_spec(os.path.join(reel, "edit", "spec.json"))
            (hook, ok, note, img), (lyric, *_), *_ = ve.measure_captions(spec, 480, 854)
            self.assertNotIn("y", lyric)                                    # only the top kinds are placed
            return hook, ok, [v / 854 for v in img.getchannel("A").getbbox()[1::2]], out
        # two heads; the higher one's face starts at 0.40 and is 0.15 tall: its head top is 0.40 − 0.45 × 0.15 = 0.3325
        hook, ok, (top, bottom), out = placed("reel-heads", lambda i: [(0.35, 0.40, 0.65, 0.55), (0.1, 0.5, 0.3, 0.6)])
        self.assertTrue(ok)
        self.assertLessEqual(bottom, 0.3325 - 0.01 + 0.001)                 # 0.01 of the height above that head …
        self.assertGreater(bottom, 0.3325 - 0.01 - 0.004)                   # … and no higher than it has to be
        self.assertIn("caption «He has no idea.»: y ", out)
        # a head near the top edge (a close-up, a hat): no room over it inside the safe zone, the caption goes under the
        # face — in one test three captions held at the safe top lay on the hats, and the check reads faces only
        hook, ok, (top, bottom), out = placed("reel-high", lambda i: [(0.35, 0.16, 0.65, 0.3)])
        self.assertTrue(ok)
        self.assertAlmostEqual(top, 0.3 + 0.01, delta=0.004)
        self.assertIn("under the lowest face under it: no room over the head inside the safe zone", out)
        # … unless a caption stands there already (the opening's subtitle at 0.50): then the safe top, and the words say
        # to look — it is never pushed under Instagram's own text or onto another caption
        hook, ok, (top, bottom), out = placed("reel-tight", lambda i: [(0.35, 0.16, 0.65, 0.47)])
        self.assertAlmostEqual(top, 0.14, delta=0.004)
        self.assertIn("at the safe top, on the head's top: no room over it or under the face — look at the sheet", out)
        # a head only after the caption has gone (from 2.5 s, frame 5 on), or beside its box: the kind's default stays
        for name, of in (("reel-later", lambda i: [(0.35, 0.40, 0.65, 0.55)] if i >= 5 else []),
                         ("reel-beside", lambda i: [(0.0, 0.40, 0.05, 0.55)])):
            self.assertNotIn("y", placed(name, of)[0])
        with faces(None):                                                   # no detector: nothing is placed by guess
            code, out = run_ve("intake", self.reel("reel-blind"))
        self.assertNotEqual(code, 0)
        self.assertFalse(os.path.exists(os.path.join(self.d, "reel-blind", "edit", "spec.json")))

    def test_final_folder_needs_every_file_and_a_fresh_ready_then_says_the_spend_and_the_warnings(self):
        d = os.path.join(self.d, "handover", "final")
        os.makedirs(os.path.join(self.d, "handover", "edit"))
        os.makedirs(d)
        json.dump({"_handoff": {"spend_usd": {"creative-director": {"lyrics": 0, "music": 0.15, "approval": "w-1"},
                                              "seedance-video": {"take": 3.09, "approval": "w-2", "cartoon": None}}}},
                  open(os.path.join(self.d, "handover", "edit", "spec.json"), "w"))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=24:duration=1",
                        "-pix_fmt", "yuv420p", os.path.join(d, "reel.mp4")], check=True)
        for f in ("caption-instagram.txt", "caption-facebook.txt", "first-comment.txt"):
            open(os.path.join(d, f), "w").write("text")
        open(os.path.join(d, "reel.check.txt"), "w").write("PASS  x\n\nNOT READY — 1 FAIL\n")
        code, out = run_ve("final", d)
        self.assertEqual(code, 1)
        self.assertIn("does not end with READY", out)
        self.assertNotIn("spend", out)
        warn = "WARN  line «Change it» audible: voice +2.5 dB over the music in 1–4 kHz, +6 is heard with ease"
        open(os.path.join(d, "reel.check.txt"), "w").write(f"PASS  x: y\n{warn}\n\n0 FAIL, 1 WARN\nREADY\n")
        code, out = run_ve("final", d)
        self.assertEqual(code, 0, out)
        self.assertEqual(out.splitlines(), ["spend in the hand-offs: script (music) $0.15, take seedance-video $3.09 — "
                                            "$3.24 in all", warn, "READY to hand over"])
        os.rename(os.path.join(d, "first-comment.txt"), os.path.join(d, "first-comment.bak"))
        self.assertIn("no first-comment.txt", run_ve("final", d)[1])
        os.rename(os.path.join(d, "first-comment.bak"), os.path.join(d, "first-comment.txt"))
        self.assertFalse(os.path.exists(os.path.join(d, ve.ABOUT)))           # an old spec has no type of opening
        spec = os.path.join(self.d, "handover", "edit", "spec.json")
        hand = json.load(open(spec))["_handoff"]
        json.dump({"_handoff": {**hand, "hook_code": "B2", "shots": 5, "opening": "Listen to this",
                                "post": {"brief": "b", "send_call": "Send this to Mom."}}}, open(spec, "w"))
        code, out = run_ve("final", d)
        self.assertEqual(code, 0, out)
        # measured on the finished reel, the ruler other reels are counted with; the scenario's 5 said beside it
        self.assertEqual(json.load(open(os.path.join(d, ve.PLAN_FIELDS))), {"hook_code": "B2", "shots": 1})
        about = open(os.path.join(d, ve.ABOUT), encoding="utf-8").read()
        for said in ("Opening type: B2", "Shots in the reel: 1 — cut counter (scenario: 5)",
                     "Ending: Send this to Mom.", "Spent on the hand-offs to the edit: scenario (music) $0.15, shoot "
                     "seedance-video $3.09 — total $3.24", warn):
            self.assertIn(said, about)
        self.assertIn("Opening: «Listen to this»", about)
        self.assertNotIn("judge", about)
        # a MAGI-2 take with an earlier try and the first frame's photo in the script's part: each named as what it is
        json.dump({"_handoff": {**json.load(open(spec))["_handoff"], "spend_usd": {
            "creative-director": {"lyrics": 0, "music": 0.15, "first_frame": 0.045, "approval": "w-1"},
            "seedance-video": {"take": 1.6, "takes_before": 1.6, "model": "sand/magi-2/image-to-video",
                               "cartoon": 0.5}}}},
            open(spec, "w"))
        self.assertEqual(run_ve("final", d)[0], 0)
        about = open(os.path.join(d, ve.ABOUT), encoding="utf-8").read()
        self.assertIn("Spent on the hand-offs to the edit: scenario (music, first-frame photo) $0.20, shoot "
                      "sand/magi-2/image-to-video (of which earlier attempts $1.60) $3.20, cartoon $0.50 — total $3.90",
                      about)
        self.assertNotIn("seedance", about)
        cd = os.path.join(self.d, "handover", "handoff-cd.json")    # the scenario's code changed after intake: the plan
        json.dump({"hook_code": "C1", "shots": [{"t": 0, "end": 1}] * 4, "opening": {"text": "Listen to this"},   # gets
                   "post": {"brief": "b", "send_call": "Send this to Dad."}}, open(cd, "w"))          # the fresh one
        self.assertEqual(run_ve("final", d)[0], 0)
        self.assertEqual(json.load(open(os.path.join(d, ve.PLAN_FIELDS)))["hook_code"], "C1")
        about = open(os.path.join(d, ve.ABOUT), encoding="utf-8").read()
        self.assertIn("Ending: Send this to Dad.", about)
        self.assertIn("Shots in the reel: 1 — cut counter (scenario: 4)", about)
        json.dump({**json.load(open(cd)), "opening": None}, open(cd, "w"))   # a reel that opens with the song
        self.assertEqual(run_ve("final", d)[0], 0)
        self.assertIn("Opening: no line\n", open(os.path.join(d, ve.ABOUT), encoding="utf-8").read())
        os.remove(cd)
        os.utime(os.path.join(d, "reel.mp4"))                       # the reel changed after its check
        self.assertIn("newer than its check", run_ve("final", d)[1])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=480x854:rate=24:duration=1",
                        "-pix_fmt", "yuv420p", os.path.join(d, "reel.mp4")], check=True)
        open(os.path.join(d, "reel.check.txt"), "w").write("READY\n")
        self.assertIn("is 480×854, not 1080×1920", run_ve("final", d)[1])

    def test_creative_director_captions_and_words_are_read(self):
        got = [ve.caption_from_handoff({"t": 0, "end": 1, "text": t, "kind": k, "where": "top"}) for t, k in (
            ("He thinks it's a song he likes.", "hook"), ("*wait… the move?!* 😳", "thought"), ("♪ Chris, at every", "lyric"),
            ("wait… his shortcut?!|😳", "thought"), ("x", "karaoke"))]
        self.assertEqual([(c["kind"], c["text"]) for c in got], [
            ("plate", "He thinks it's a song he likes."), ("thought", "wait… the move?!|😳"), ("karaoke", "♪ Chris, at every"),
            ("thought", "wait… his shortcut?!|😳"), ("karaoke", "x")])
        self.assertTrue(all("where" not in c for c in got))                 # known and unused: editing places the caption
        self.assertEqual(ve.caption_from_handoff({"t": 0, "end": 1, "text": "x", "kind": "hook", "y": 0.2, "size": 24})["y"], 0.2)
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
            ve.caption_from_handoff({"t": 0, "end": 1, "text": "example-bakery.com", "kind": "site"})
        self.assertIn("only in the post", str(e.exception.code))
        words = os.path.join(self.d, "words.json")
        json.dump({"words": [{"w": "Chris,", "start": 0.34, "end": 0.9}], "gaps": [[12.4, 13.6]]}, open(words, "w"))
        self.assertEqual(ve.song_words({"words": words}), [(0.34, 0.9, "Chris,")])


class LinearGates(unittest.TestCase):
    """Gates that once let READY through without proof."""

    @classmethod
    def setUpClass(cls):
        cls.d = reel_edit("ve-gates-")
        room_take(os.path.join(cls.d, "room.mp4"), secs=4.0, shouts=((1.0, 1.6),), moves=())
        wav(os.path.join(cls.d, "a.wav"), song(1, secs=10.0))
        x = song(1, secs=10.0)
        x[:int(3 * SR)] = 0
        wav(os.path.join(cls.d, "late.wav"), x)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.dirname(cls.d), True)

    def spec(self, name, **kw):
        s = {"size": [480, 854], "fps": 24, "out": name + ".mp4", "fade_out": 0,
             "picture": [{"take": "room.mp4", "from": 0, "to": 4.0}],
             "captions": [{"t": 0.0, "end": 4.0, "text": "He has no idea.", "kind": "plate"}]}
        s.update(kw)
        p = os.path.join(self.d, name + ".json")
        json.dump(stamp(s, self.d), open(p, "w"))
        return p

    def test_a_song_that_opens_in_silence_fails_though_it_starts_at_zero(self):
        spec = self.spec("silent-intro", songs=[{"file": "late.wav", "at": 0.0, "song_at": 0.0}])
        self.assertEqual(run_ve("render", spec)[0], 0)
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  the song comes in on time and on sound: first song at 0.00 s, its own first 0.5 s there at -180 "
                      "dB — it comes in on silence", out)
        self.assertEqual(code, 1)

    def test_the_scenario_line_cannot_leave_the_spec(self):
        spec = self.spec("lost-line", _handoff={"line": "Oh, come on."})
        self.assertEqual(run_ve("render", spec)[0], 0)
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  the scenario's line is in the spec", out)
        self.assertIn("NOT READY", out)

    def test_a_song_without_words_keeps_the_check_not_ready(self):
        spec = self.spec("no-words", take_gain_db=-120, songs=[{"file": "a.wav", "at": 0.0, "song_at": 0.0}])
        self.assertEqual(run_ve("render", spec)[0], 0)
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  the end does not cut a sung word: a song playing there has no words file", out)
        self.assertIn("\n1 FAIL, 0 WARN\nNOT READY — 1 FAIL", out)
        self.assertEqual(code, 1)

    def test_a_line_with_no_voice_under_it_is_not_passed(self):
        json.dump([[0.1, 0.4, "la"]], open(os.path.join(self.d, "w.json"), "w"))
        spec = self.spec("no-voice", take_gain_db=-120, songs=[{"file": "a.wav", "at": 0.0, "song_at": 0.0, "words": "w.json"}],
                         lines=[{"text": "Change it", "t": 1.0, "end": 1.6}])
        code, out = run_ve("render", spec)
        self.assertIn("line «Change it»: no voice in the takes' sound there", out)
        code, out = run_ve("check", spec)
        self.assertIn("FAIL  line «Change it» audible: no voice in the takes' sound at 1.00–1.60 s", out)

    def test_the_cartoon_sound_must_play_on_its_picture(self):
        cartoon = os.path.join(self.d, "cartoon.mp4")
        take(cartoon, secs=8.0, clicks=(1.3, 2.9, 4.4, 6.1), noise=0.05)
        shutil.copy(cartoon, os.path.join(self.d, "cartoon-copy.mp4"))
        for offset, from_, status in ((1.0, 1.0, "PASS"), (0.0, 1.0, "FAIL")):
            spec = ve.load_spec(self.spec(f"tv-{offset}", screen={"cartoon": "cartoon.mp4", "offset": offset},
                                          sounds=[{"file": "cartoon-copy.mp4", "at": 0, "from": from_, "steady": True}]))
            rep = ve.Report()
            with self.subTest(offset=offset), contextlib.redirect_stdout(io.StringIO()):
                ve.screen_sync(rep, spec)
                self.assertEqual(rep.rows[0][0], status, rep.rows)

    def test_intake_wants_the_line_on_both_sides_and_words_it_can_read(self):
        reel = os.path.join(self.d, "reel-gates")
        os.makedirs(reel, exist_ok=True)
        for f in ("scenario.md", "gates.json"):
            open(os.path.join(reel, f), "w").write("x")
        shutil.copy(os.path.join(self.d, "room.mp4"), os.path.join(reel, "take.mp4"))
        shutil.copy(os.path.join(self.d, "a.wav"), os.path.join(reel, "song.wav"))
        json.dump({"words": []}, open(os.path.join(reel, "words.json"), "w"))
        cd = {"scenario": "scenario.md", "song": {"file": "song.wav", "words": "words.json", "song_at": 0},
              "captions": [{"t": 0, "end": 4, "text": "x", "kind": "hook"}], "post": {"brief": "b"}, "spend_usd": {"music": 0}}
        sv = {"take": "take.mp4", "verdict": "keep", "keep": [[0, 4.0]], "gates": "gates.json",
              "line_in_take": {"t": 1.0, "end": 1.6}, "spend_usd": {"take": 1, "approval": "x"}}
        json.dump(cd, open(os.path.join(reel, "handoff-cd.json"), "w"))
        json.dump(sv, open(os.path.join(reel, "handoff-sv.json"), "w"))
        code, out = run_ve("intake", reel)
        self.assertNotEqual(code, 0)
        self.assertIn("the take carries `line_in_take`, the scenario has no `line`", out)
        self.assertIn("holds no words", out)


class LineOwnerDocs(unittest.TestCase):
    """The return of a line over sung words has its door in creative-director (step 5), and the hand-off says a line may be
    absent. The sibling part runs when creative-director is installed beside this skill, else it is skipped."""

    def test_line_owner_creative_director_takes_the_return(self):
        self.assertIn("creative-director step 5", ve.over_song(["la@1.0"]))
        cd = os.path.join(HERE, "..", "..", "creative-director")
        path = os.path.join(cd, "assets", "handoff-cd.example.json")
        if not os.path.exists(path) or not os.path.exists(os.path.join(cd, "SKILL.md")):
            self.skipTest("creative-director is not installed beside video-edit")
        skill = open(os.path.join(cd, "SKILL.md"), encoding="utf-8").read()
        row = next((r for r in skill.splitlines() if r.startswith("| The edit returned: a spoken line over the singing")), "")
        self.assertTrue(row, "no row for the return in creative-director's request table")
        self.assertIn("Step 5", row)                                        # ve's FAIL sends it to step 5 …
        self.assertIn("a new `handoff-cd.json`", row)                       # … and then a new hand-off
        example = json.load(open(path, encoding="utf-8"))
        self.assertIn("null in a reel without", example["_comment"])        # the hand-off says a line may be absent
        self.assertEqual(ve.unknown_fields(example, "creative-director"), [])
