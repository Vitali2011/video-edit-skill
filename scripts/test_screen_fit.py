#!/usr/bin/env python3
"""screen_fit.py on a synthetic take: a bright quad on a dark textured wall, a striped figure walking, an injected camera
shake and drift. The hold and the insert are judged by orange dots on the wall found in the finished file: they carry the
TV's corners into it, so nothing here comes from the tool. No media files, nothing paid.

  cd skills/video-edit/scripts && python3 -m pytest test_screen_fit.py -q
Needs ffmpeg, numpy and OpenCV (uv run --no-project --python 3.12 --with numpy --with opencv-python-headless --with pytest
python -m pytest test_screen_fit.py -q).
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W, H, N, FPS, PAD = 240, 426, 24, 24, 20
QUAD = np.array([[42, 40], [198, 44], [194, 138], [46, 142]], np.float32)      # tl, tr, br, bl of the screen
BEZEL = np.array([[37, 35], [203, 39], [199, 143], [41, 147]], np.int32)
DOTS = [(26, 40), (214, 40), (26, 226), (214, 226), (26, 396), (214, 394)]     # on the wall, off the screen and the figure
CARTOON = (200, 40, 200)
CORNER_TOL = 3.0                                                               # px; the tool's --grow 2 is inside it
MASK_TOL = 3.5     # px, corners read off the insert's colour mask: --grow 2, a contour vertex on whole pixels (≤1), the
                   # anti-aliased edge (½). Through mp4v the blurred edge shrank the mask under 3.0; lossless, Linux CI 3.13


def scene():
    """The room, PAD wider than the frame on each side: warm dark wall with texture, TV, orange dots."""
    rng = np.random.default_rng(3)
    n = cv2.GaussianBlur(rng.standard_normal((H + 2 * PAD, W + 2 * PAD)).astype(np.float32), (0, 0), 5)
    n /= np.abs(n).max()
    room = np.clip(np.stack([35 + 30 * n, 50 + 35 * n, 70 + 40 * n], 2), 0, 255).astype(np.uint8)
    cv2.fillConvexPoly(room, BEZEL + PAD, (14, 12, 12))
    cv2.fillConvexPoly(room, (QUAD + PAD).astype(np.int32), (245, 225, 205), cv2.LINE_AA)        # pale blue, BGR
    for x, y in DOTS:
        cv2.circle(room, (x + PAD, y + PAD), 4, (20, 110, 255), -1, cv2.LINE_AA)
    return room


def shake(n, amp=2.0, drift=(8.0, -8.0)):
    """The injected camera move of each frame: up to amp px of its own every frame, plus a slow drift away and back, so
    the middle frame, which the tool aligns to, is not where the camera is on average."""
    return np.random.default_rng(11).uniform(-amp, amp, (n, 2)) + np.outer(1 - np.abs(np.linspace(-1, 1, n)), drift)


def frame(room, i, move):
    """Frame i: the figure walks through the room, then the whole picture moves with the camera."""
    im = room.copy()
    x = int(129 + 38 * np.sin(i / 4)) + PAD
    for k, y in enumerate(range(170 + PAD, 340 + PAD, 14)):                    # stripes: all the contrast is on the figure
        cv2.rectangle(im, (x - 38, y), (x + 38, y + 13), (235, 235, 235) if k % 2 else (5, 5, 5), -1)
    m = np.float32([[1, 0, move[0] - PAD], [0, 1, move[1] - PAD]])
    return cv2.warpAffine(im, m, (W, H), flags=cv2.INTER_LINEAR)


def write(path, frames, size, fps=FPS):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg could not write {path}")


def read(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def dots_of(f):
    """len(DOTS) × 2: the orange dots of a frame in the order of DOTS, each by the centroid of its own pixels."""
    b, _, r = (f[..., i].astype(np.int16) for i in range(3))
    _, _, st, cen = cv2.connectedComponentsWithStats(((r > 150) & (r - b > 90)).astype(np.uint8))
    seen = np.array([c for c, s in zip(cen[1:], st[1:]) if s[cv2.CC_STAT_AREA] >= 8])
    return np.stack([seen[np.argmin(np.linalg.norm(seen - p, axis=1))] for p in DOTS])


def jitter(path):
    """Mean frame-to-frame step of the dots, px at the file's size, with the slow drift taken out: the camera's shake."""
    t = np.stack([dots_of(f) for f in read(path)]).mean(1)
    fast = t - np.stack([np.convolve(np.pad(t[:, k], 2, mode="edge"), np.ones(5) / 5, "valid") for k in (0, 1)], 1)
    return float(np.abs(np.diff(fast, axis=0)).mean())


def tv_corners(f):
    """tl, tr, br, bl of the TV in a finished frame: QUAD carried there by the wall dots found in that frame."""
    M, _ = cv2.estimateAffinePartial2D(np.float32(DOTS), np.float32(dots_of(f)))
    return cv2.transform(QUAD[None], M)[0]


def insert_corners(f):
    """tl, tr, br, bl of the cartoon in a frame, by its own pixels."""
    m = (np.abs(f.astype(np.int16) - CARTOON).sum(2) < 120).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    q = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)[:, 0].astype(np.float64)
    s, d = q.sum(1), q[:, 0] - q[:, 1]
    return np.array([q[s.argmin()], q[d.argmax()], q[s.argmax()], q[d.argmin()]])


@unittest.skipUnless(cv2 is not None and shutil.which("ffmpeg"), "needs OpenCV and ffmpeg")
class ScreenFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import screen_fit
        cls.sf = screen_fit
        cls.d = tempfile.mkdtemp(prefix="screen-fit-test-")
        room, cls.moves = scene(), shake(N)
        cls.frames = [frame(room, i, cls.moves[i]) for i in range(N)]
        cls.room = os.path.join(cls.d, "room.mp4")
        write(cls.room, cls.frames, (W, H))
        cls.cartoon = os.path.join(cls.d, "cartoon.mp4")
        write(cls.cartoon, [np.full((90, 160, 3), CARTOON, np.uint8)] * N, (160, 90))
        cls.args = [cls.room, cls.cartoon, "--size", f"{W}x{H}", "--stabilize", "--ignore", "0.2,0.36,0.88,0.84"]
        cls.held = cls.stabilized("held", "pass")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, True)

    @classmethod
    def stabilized(cls, name, code):
        """The tool's main() on the take, with `code` run first (to break it on purpose); returns the output path."""
        out = os.path.join(cls.d, name + ".mp4")
        argv = [cls.args[0], cls.args[1], out] + cls.args[2:]
        boot = f"import sys, numpy as np, screen_fit; {code}; sys.argv = ['screen_fit'] + {argv!r}; screen_fit.main()"
        subprocess.run([sys.executable, "-c", boot], cwd=HERE, check=True, capture_output=True, timeout=120)
        return out

    def test_fit_finds_the_quad(self):
        got = self.sf.fit(self.sf.glow(self.frames[0]))
        self.assertLess(np.abs(got - (QUAD + self.moves[0])).max(), 2.0, got)

    def test_stabilize_stops_the_shake_of_the_room(self):
        before = jitter(self.room)
        self.assertGreater(before, 1.5)                  # the shake is there and the dots see it
        after = jitter(self.held)
        self.assertLess(after, 0.3)
        self.assertLess(after, before / 4)

    def test_the_measure_sees_a_hold_that_does_nothing(self):
        # room_path off: the frames are not moved — the same measure must then show the shake still there
        off = "screen_fit.room_path = lambda frames, *_: np.repeat(np.eye(2, 3)[None], len(frames), 0)"
        self.assertGreater(jitter(self.stabilized("not-held", off)), 1.0)

    def test_people_left_in_the_alignment_stop_the_run(self):
        # no --ignore: the figure pulls the alignment off the room, and one lost frame would carry over to every next one
        r = subprocess.run([sys.executable, "screen_fit.py", self.args[0], self.args[1], os.path.join(self.d, "o.mp4"), "--size",
                            f"{W}x{H}", "--stabilize"], cwd=HERE, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("didn't align", r.stderr)

    def test_the_cartoon_fills_the_screen(self):
        f = read(self.held)[N // 2]
        x0, y0 = (QUAD.min(0) + 12).astype(int)
        x1, y1 = (QUAD.max(0) - 12).astype(int)
        self.assertLess(np.abs(f[y0:y1, x0:x1].astype(np.int16) - CARTOON).mean(), 25)

    def test_the_insert_sits_on_the_tv_in_every_frame(self):
        fr = read(self.held)
        off = [np.abs(insert_corners(f) - tv_corners(f)).max() for f in fr]
        self.assertEqual(len(off), N)
        worst = int(np.argmax(off))
        self.assertLess(max(off), MASK_TOL, f"frame {worst}: insert {insert_corners(fr[worst]).round(2).tolist()} "
                        f"tv {tv_corners(fr[worst]).round(2).tolist()}; all {np.round(off, 2).tolist()}")

    def test_no_edge_of_the_frame_is_bare(self):
        for i, f in enumerate(read(self.held)):
            edge = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]])
            self.assertGreater(edge.max(1).min(), 12, f"frame {i}: the warp's empty border shows")


@unittest.skipUnless(cv2 is not None and shutil.which("ffmpeg"), "needs OpenCV and ffmpeg")
class EdgeLeavesTheFrame(unittest.TestCase):
    """One test take: the phone drifts and the TV's left edge leaves the picture. Fitted to the glow in every frame, the
    frame border was taken for the screen's edge: the left corners wandered with the drift and the cartoon stretched and
    shook against the walls. Now an edge with under half its samples inside the frame is lost, and its corners are carried
    as a rigid frame by the measured ones."""
    START, END = 0, -64                                # camera drift, px: tl.x 42 → −22, off the frame after a third
    COLS = (0.12, 0.88)                                # white stripes down the cartoon at these parts of its width…
    ROW = 0.8                                          # …and one across it at this part of its height

    @classmethod
    def setUpClass(cls):
        global PAD
        cls.d = tempfile.mkdtemp(prefix="screen-fit-edge-")
        PAD, keep = 80, PAD                             # the wall runs on past the drift: no black edge comes in
        try:
            room = scene()
            cls.moves = np.stack([np.linspace(cls.START, cls.END, N), np.zeros(N)], 1)
            frames = [frame(room, i, cls.moves[i]) for i in range(N)]
        finally:
            PAD = keep
        cls.room = os.path.join(cls.d, "room.mp4")
        write(cls.room, frames, (W, H))
        c = np.full((90, 160, 3), CARTOON, np.uint8)
        for x in cls.COLS:
            c[:, int(160 * x) - 2:int(160 * x) + 2] = 255
        c[int(90 * cls.ROW) - 2:int(90 * cls.ROW) + 2] = 255
        cls.cartoon = os.path.join(cls.d, "cartoon.mp4")
        write(cls.cartoon, [c] * N, (160, 90))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, True)

    def stray(self, *extra):
        """Largest distance, px, between a stripe in the output and where it lies on the true TV, over the frames: both
        side stripes along the screen's middle row, the cross stripe along its middle column."""
        out = os.path.join(self.d, "o%d.mp4" % len(extra))
        subprocess.run([sys.executable, "screen_fit.py", self.room, self.cartoon, out, "--size", f"{W}x{H}",
                        *extra],
                       cwd=HERE, check=True, capture_output=True, timeout=120)
        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        worst = 0.0
        for i, f in enumerate(read(out)):
            q = QUAD + self.moves[i]
            c = q.mean(0)
            q = q + 2 * (q - c) / np.linalg.norm(q - c, axis=1, keepdims=True)   # the tool's --grow 2: the true place
            M = cv2.getPerspectiveTransform(unit, q.astype(np.float32))
            at = lambda u, v: cv2.perspectiveTransform(np.float32([[[u, v]]]), M)[0, 0]
            hot = (f.astype(np.int16) > 225).all(2)
            y = int(round(at(0.5, 0.5)[1] + 4))                           # a row clear of the cross stripe
            for x in self.COLS:
                (x0, y0), (x1, y1) = at(x, 0), at(x, 1)
                want = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
                if not 3 <= want <= W - 4:
                    continue                                             # this stripe's part of the TV is off the frame
                xs = np.nonzero(hot[y])[0]
                near = xs[np.abs(xs - want) < 25]
                worst = max(worst, abs(near.mean() - want) if near.size else 99.0)
            cx = int(round(at(0.5, self.ROW)[0]))
            (x0, y0), (x1, y1) = at(0, self.ROW), at(1, self.ROW)
            want = y0 + (y1 - y0) * (cx - x0) / (x1 - x0)
            ys = np.nonzero(hot[:, cx])[0]
            near = ys[np.abs(ys - want) < 25]
            worst = max(worst, abs(near.mean() - want) if near.size else 99.0)
        return worst

    def test_the_insert_holds_on_the_tv(self):
        self.assertLess(self.stray(), CORNER_TOL)

    def test_the_room_off_the_screen_is_not_reencoded_lossy(self):
        # one test take: OpenCV's mp4v between the frames and x264 blocked the edges of whoever moves («video noise where
        # grandma moves»); below the TV the output now matches --base as one x264 pass does
        out = os.path.join(self.d, "based.mp4")
        subprocess.run([sys.executable, "screen_fit.py", self.room, self.cartoon, out, "--size", f"{W}x{H}",
                        "--base", self.room, "--ignore", "0.0,0.36,1.0,0.84"],
                       cwd=HERE, check=True, capture_output=True, timeout=120)
        e = np.stack(read(out))[:, 170:].astype(np.float64) - np.stack(read(self.room))[:, 170:]
        psnr = 10 * np.log10(255 ** 2 / (e ** 2).mean())
        self.assertGreater(psnr, 44.0, psnr)              # 45.9 when measured; through mp4v 38.0; one x264 pass alone 46.1

    def test_a_tagged_base_keeps_its_colour(self):
        # review of PR 463: a bt709-tagged --base was read by its tag and written back as BT.601, the whole room shifted
        tagged = os.path.join(self.d, "tagged.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.room, "-c:v", "libx264", "-crf", "10", "-colorspace",
                        "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", tagged], check=True)
        out = os.path.join(self.d, "tagged-out.mp4")
        subprocess.run([sys.executable, "screen_fit.py", self.room, self.cartoon, out, "--size", f"{W}x{H}",
                        "--base", tagged, "--ignore", "0.0,0.36,1.0,0.84"], cwd=HERE, check=True, capture_output=True,
                       timeout=120)
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", out, "-i", tagged, "-filter_complex",
                            f"[0:v]crop={W}:{H - 170}:0:170[a];[1:v]crop={W}:{H - 170}:0:170[b];[a][b]psnr", "-f", "null",
                            "-"], capture_output=True, text=True).stderr
        psnr = float(r[r.rindex("PSNR y:") + 7:].split()[0])
        self.assertGreater(psnr, 44.0, psnr)              # 51.5 when measured; read by the tag and written as BT.601, 41.5
        tag = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space",
                              "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
        self.assertEqual(tag, "bt709")

    def test_a_base_of_another_size_is_refused_and_the_output_kept(self):
        # review of PR 463: read as a byte stream, a bigger --base came out scrambled with exit code 0; and a run that
        # fails must not leave a cut file where the last good output was
        big = os.path.join(self.d, "big.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.room, "-vf", f"scale={2 * W}:{2 * H}", big], check=True)
        out = os.path.join(self.d, "kept.mp4")
        with open(out, "wb") as fh:
            fh.write(b"last good output")
        for base in (big, os.path.join(self.d, "short.mp4")):
            if base.endswith("short.mp4"):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.room, "-frames:v", str(N // 2), base], check=True)
            r = subprocess.run([sys.executable, "screen_fit.py", self.room, self.cartoon, out, "--size", f"{W}x{H}",
                                "--base", base, "--ignore", "0.0,0.36,1.0,0.84"], cwd=HERE, capture_output=True, timeout=120)
            self.assertNotEqual(r.returncode, 0, base)
            with open(out, "rb") as fh:
                self.assertEqual(fh.read(), b"last good output", base)

    def test_the_old_fit_lets_it_slide(self):
        # the measure sees the old way's fault: the same take with --keep-lost-edges strays far more
        self.assertGreater(self.stray("--keep-lost-edges"), 10.0)


class EdgeLeavesBeforeTheMiddle(EdgeLeavesTheFrame):
    """Review of PR 462: the left edge is out of frame from about a third in, so most of the take has no whole TV; and the
    drift is fast, so a median "covered" check or edge padding of the smoothing would lag at the take's ends."""
    START, END = -30, -64                              # tl.x 12 → −22: out from about frame 8 of 24


if __name__ == "__main__":
    unittest.main()
