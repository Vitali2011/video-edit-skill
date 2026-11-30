#!/usr/bin/env python3
"""Put a clip (a cartoon) onto the blank glowing TV of a room take — locally, $0. Whatever enters the screen from below stays in front.

  python3 screen_fit.py <room.mp4> <cartoon.mp4> <out.mp4> [--offset S] [--size 1080x1920] [--grow PX] [--base BIG.mp4]
                        [--stabilize [--ignore X0,Y0,X1,Y1]] [--stroke PX]

Needs numpy and OpenCV (uv run --no-project --python 3.12 --with numpy --with opencv-python-headless python screen_fit.py …).
Order of work, what failed, limits — references/screen-insert.md.

Why not an earlier one-shape compositor: it took the screen's shape once and moved it by the screen's top edge; in one
test take the top right corner is a few pixels above the frame and the phone sways ~37 px, so the insert left a blue strip
on the left and tilted at the end. Here every frame fits four straight lines to the glow's own edges (top only where it is
inside the frame), the corners are their crossings (a corner may lie outside the frame), smoothed over 7 centred frames.
An edge with under half its samples inside the frame is lost (one test take): its corners ride the measured ones as a
rigid frame (--keep-lost-edges: the old way, for comparison).
--base: the same take already finished at the output size (ve.py `to_frame`: Lanczos, unsharp after an enlargement); the
screen is still fitted on the 480p take, the cartoon is laid on the finished frames. The cartoon plays from room second S (negative S skips its first -S seconds); its last frame holds. Video only —
the room's own sound is kept.
--stabilize: the whole camera can shake while a child stomps, whatever the prompt says (one test take: jumps up
to 8 px a frame at 1080 while he walks, 0.5 px of shake while he sits), and no edge trick hides that. Every frame is aligned to
the middle frame of the room by masked ECC (cv2.findTransformECC); --ignore is the box people move in, in parts of the frame.
It takes the shake out and most of the drift: a slow residue stays (there 8×10 px over 16 s). The cartoon follows the TV's frame
in the held picture, smoothed over a second: there the frame's fast jitter is 0.4 px, its slow change of perspective up to 12 px.
--stroke PX draws a dark line along the insert's edge, over the bezel; it also crosses whatever stands in front of the screen.
"""
import argparse, json, os, subprocess

import cv2
import numpy as np


def glow(frame):
    # bright and not warm: the glow runs from pale blue to near white (its upper left is almost white, and a hue window
    # dropped it); the lamp and the lit wall are warm (red above blue)
    b, g, r = (frame[..., i].astype(np.int16) for i in range(3))
    m = ((frame.max(2) > 185) & (b >= r + 4)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def steady(Q, sigma=24.0):
    """Corners n × 4 × 2 smoothed over time with a Gaussian of sigma frames: slow change stays, jitter goes."""
    r = int(3 * sigma)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    pad = np.pad(Q, ((r, r), (0, 0), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda v: np.convolve(v, w, mode="valid"), 0, pad)


def room_path(frames, Q, ignore):
    """2×3 matrices taking the middle frame's coordinates to each frame's, from the still parts of the room."""
    gray = [np.float32(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    h, w = gray[0].shape
    mask = np.full((h, w), 255, np.uint8)
    if ignore:
        x0, y0, x1, y1 = ignore
        mask[int(h * y0):int(h * y1), int(w * x0):int(w * x1)] = 0
    n = len(frames)
    ref = n // 2
    inner = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(inner, Q[ref].astype(np.int32), 1)
    mask[cv2.erode(inner, np.ones((15, 15), np.uint8)) > 0] = 0        # the flat glow says nothing
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    P = [None] * n
    P[ref] = np.eye(2, 3, dtype=np.float32)
    worst = 1.0
    for i in list(range(ref + 1, n)) + list(range(ref - 1, -1, -1)):
        cc, P[i] = cv2.findTransformECC(gray[ref], gray[i], P[i - 1 if i > ref else i + 1].copy(), cv2.MOTION_EUCLIDEAN,
                                        crit, mask, 5)
        worst = min(worst, cc)
    print(f"--stabilize: room aligned to frame {ref}, worst correlation {worst:.3f}")
    if worst < 0.9:                                                    # one lost frame would carry over to every next one
        raise SystemExit("--stabilize: the room didn't align; is --ignore over the people?")
    return np.array(P, np.float64)


def cover_zoom(moves, W, H):
    """The smallest zoom about the centre that leaves no bare edge: moves take the fixed picture to each finished frame."""
    c = np.array([W / 2, H / 2])
    box = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float64)
    for z in np.arange(1.0, 1.2, 0.001):
        pts = (box - c) / z + c
        if all(((pts @ M[:, :2].T + M[:, 2]) >= 0).all() and ((pts @ M[:, :2].T + M[:, 2]) <= [W, H]).all() for M in moves):
            return float(z)
    raise SystemExit("--stabilize: the shake needs more than a 20 % zoom")


def cross(h, v):
    """h: y = a*x + b, v: x = c*y + d."""
    a, b = h
    c, d = v
    y = (a * d + b) / (1 - a * c)
    return c * y + d, y


def rfit(x, y):
    """A straight line through the edge samples that ignores the ones something covers (one test take: the boy's
    helmet lifted «like a rocket» covers the bottom of the screen for ~1 s and pulled the bottom edge up 9 px — the
    insert jumped). Two passes of dropping samples more than 1.5 px off the line."""
    p = np.polyfit(x, y, 1)
    for _ in range(2):
        ok = np.abs(np.polyval(p, x) - y) <= 1.5
        if ok.sum() < max(10, len(x) // 3):
            break
        p = np.polyfit(x[ok], y[ok], 1)
    return p


def fit_lines(m):
    """The four corners and which edges are lost: an edge keeps only its samples inside the frame, and one left with
    under half of them is lost (one test take: the TV's left edge slid out of the picture, the glow ran to the frame's
    border and its line was the border — the left corners wandered 42 px against the room). A lost edge's corners are
    not measured in that frame; `fill_lost` carries them."""
    h, w = m.shape
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cols = np.arange(x0 + (x1 - x0) // 10, x1 - (x1 - x0) // 10)
    rows = np.arange(y0, y1 + 1)
    top = np.array([np.argmax(m[:, c]) for c in cols])
    bot = np.array([m.shape[0] - 1 - np.argmax(m[::-1, c]) for c in cols])
    has = np.array([m[r].any() for r in rows])
    rows = rows[has]
    lef = np.array([np.argmax(m[r]) for r in rows])
    rig = np.array([m.shape[1] - 1 - np.argmax(m[r, ::-1]) for r in rows])
    # the side edges are near-vertical: only rows whose first (last) glow pixel lies on them, not on a slanted top or
    # bottom (one test take: the screen is seen at an angle and its top is cut by the frame)
    lk, rk = lef <= lef.min() + 6, rig >= rig.max() - 6
    keep = [top > 1, rk & (rig < w - 2), bot < h - 2, lk & (lef > 1)]   # each edge only where it is inside the frame
    whole = [np.ones_like(top, bool), rk, np.ones_like(bot, bool), lk]
    lost = [k.sum() < max(10, whole_.sum() / 2) for k, whole_ in zip(keep, whole)]
    use = [k if not l_ else whole_ for k, whole_, l_ in zip(keep, whole, lost)]   # a lost edge's line is still drawn
    T = rfit(cols[use[0]], top[use[0]])
    R = rfit(rows[use[1]], rig[use[1]])
    B = rfit(cols[use[2]], bot[use[2]])
    L = rfit(rows[use[3]], lef[use[3]])
    q = np.array([cross(T, L), cross(T, R), cross(B, R), cross(B, L)], np.float64)   # tl, tr, br, bl
    return q, np.array(lost)                                                          # lost: top, right, bottom, left


def fit(m):
    return fit_lines(m)[0]


def fill_lost(Q, lost):
    """Corners of a lost edge, carried as a rigid frame: the TV in the nearest frame where all four edges are measured,
    moved by the shift, turn and scale that fit this frame's measured corners to the same corners there."""
    bad = np.zeros(Q.shape[:2], bool)                                  # n × 4 corners
    for e, (a, b) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):     # top: tl tr, right: tr br, bottom: br bl, left: bl tl
        bad[lost[:, e], a] = bad[lost[:, e], b] = True
    whole = np.nonzero(~bad.any(1))[0]
    if not bad.any():
        return Q, 0
    if not whole.size:
        raise SystemExit("the TV is never whole in the picture: an edge is off the frame in every frame")
    Q = Q.copy()
    for i in np.nonzero(bad.any(1))[0]:
        good = ~bad[i]
        if good.sum() < 2:
            raise SystemExit(f"frame {i}: under two corners of the TV are measured; too much of the screen is off the frame")
        r = whole[np.argmin(np.abs(whole - i))]
        z0 = Q[r, good] @ [1, 1j]
        z1 = Q[i, good] @ [1, 1j]
        c0, c1 = z0.mean(), z1.mean()
        k = np.vdot(z0 - c0, z1 - c1) / np.vdot(z0 - c0, z0 - c0)       # z1 = c1 + k (z0 - c0): shift, turn, scale
        zf = c1 + k * (Q[r, ~good] @ [1, 1j] - c0)
        Q[i, ~good] = np.stack([zf.real, zf.imag], 1)
    return Q, int(bad.any(1).sum())


def occluder(f, m, q):
    """What stands in front of the screen (a head, a helmet): inside the screen, not glowing, entering from its bottom
    edge, as one whole shape with its holes filled (the helmet's highlights read as glow). 0/255 at the room's size;
    tuned on a white helmet (colour match below the frame), a dark head is not tested."""
    h, w = m.shape
    inner = np.zeros((h, w), np.uint8)
    c = q.mean(0)
    cv2.fillConvexPoly(inner, (c + (q - c) * (1 - 3 / np.linalg.norm(q - c, axis=1, keepdims=True))).astype(np.int32), 1)
    occ = ((inner > 0) & ~m).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(occ)
    bottom = max(q[2][1], q[3][1]) - 6
    keep = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area >= 30 and y + bh >= bottom:
            keep[lab == i] = 255
    if not keep.any():
        return None
    flood = keep.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    keep |= cv2.bitwise_not(flood)                                    # fill holes
    # the rim of a white helmet over the white-blue glow is washed out in a 480p take (the user saw «a haze… a rim on the
    # helmet»): pull the cut-out in by a pixel, so the cartoon covers the hazy rim
    # a helmet or a head is round: its convex hull gives a smooth outline instead of the 480p staircase
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(keep)
    for c_ in cs:
        cv2.fillConvexPoly(hull, cv2.convexHull(c_), 255)
    return cv2.erode(hull & inner * 255, np.ones((3, 3), np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("room"); ap.add_argument("cartoon"); ap.add_argument("out")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--base", help="the take finished at the output size; frames to lay the cartoon on")
    ap.add_argument("--grow", type=float, default=2.0, help="push each edge out by this many pixels of the room take, "
                    "so the insert covers the glow's soft fringe up to the TV's own dark bezel")
    ap.add_argument("--stabilize", action="store_true", help="align every frame to the still room; the cartoon follows the TV's frame")
    ap.add_argument("--ignore", help="x0,y0,x1,y1 in parts of the frame: the box people move in; needed if anyone moves")
    ap.add_argument("--keep-lost-edges", action="store_true", help="the old way, for comparison: an edge that "
                    "left the frame is fitted to the frame's border")
    ap.add_argument("--stroke", type=float, default=0, help="dark line of this width along the insert's edge, at the output size")
    a = ap.parse_args()
    W, H = (int(x) for x in a.size.split("x"))
    room, tv = cv2.VideoCapture(a.room), cv2.VideoCapture(a.cartoon)
    fps, tfps = room.get(cv2.CAP_PROP_FPS), tv.get(cv2.CAP_PROP_FPS)
    tframes = []
    while True:
        ok, f = tv.read()
        if not ok:
            break
        tframes.append(f)
    frames = []
    while True:
        ok, f = room.read()
        if not ok:
            break
        frames.append(f)
    h0, w0 = frames[0].shape[:2]
    G = [glow(f) for f in frames]
    fits = [fit_lines(g) for g in G]
    Q = np.array([q for q, _ in fits])                                 # n × 4 corners × xy
    if not a.keep_lost_edges:
        Q, carried = fill_lost(Q, np.array([l_ for _, l_ in fits]))
    else:
        carried = 0
    # a frame whose corner jumps more than 2 px off the line through its ±12 neighbours is covered (one test
    # take: the white helmet merged with the glow at 14.4–14.6 s and pulled the bottom-left corner up 9 px, which the
    # line fit could not see); its corners are drawn straight between the clean frames on both sides. A line, not the
    # median: on a steady drift the median of a window cut by the take's end lags, and every end frame read as covered
    n_ = len(Q)
    med = np.empty_like(Q)
    for i in range(n_):
        t_ = np.arange(max(0, i - 12), min(n_, i + 13))
        A = np.stack([np.ones(len(t_)), t_ - i], 1)
        coef = np.linalg.lstsq(A, Q[t_].reshape(len(t_), -1), rcond=None)[0]
        med[i] = coef[0].reshape(4, 2)
    bad = (np.abs(Q - med) > 2).any(axis=(1, 2))
    if bad.any() and (~bad).sum() >= 2:
        idx = np.arange(n_)
        for j in range(4):
            for xy in range(2):
                Q[bad, j, xy] = np.interp(idx[bad], idx[~bad], Q[~bad, j, xy])
    k = 7
    pad = np.pad(Q, ((k // 2, k // 2), (0, 0), (0, 0)), mode="reflect", reflect_type="odd")   # ends continue the motion, no lag
    Qraw = Q.copy()
    Q = np.stack([pad[i:i + k].mean(0) for i in range(len(frames))])
    Qs = Q.copy()                                                      # room-size quads, for the occluder
    moves = None
    if a.stabilize:
        P = room_path(frames, Qraw, [float(x) for x in a.ignore.split(",")] if a.ignore else None)
        # the TV in the held picture, frame by frame; the cartoon rides its smoothed path
        back = np.stack([cv2.transform(Qraw[i][None], cv2.invertAffineTransform(P[i]))[0] for i in range(len(frames))])
        Q = steady(back)
        s_ = np.diag([W / w0, H / h0, 1.0])
        big_moves = [(s_ @ np.vstack([p, [0, 0, 1]]) @ np.linalg.inv(s_))[:2] for p in P]
        zoom = cover_zoom(big_moves, W, H)
        Zi = np.array([[1 / zoom, 0, W / 2 * (1 - 1 / zoom)], [0, 1 / zoom, H / 2 * (1 - 1 / zoom)], [0, 0, 1]])
        moves = [(np.vstack([M, [0, 0, 1]]) @ Zi)[:2] for M in big_moves]
        print(f"--stabilize: zoom {zoom:.3f} to hide the moved edges; the TV's frame within "
              f"{np.abs(back - Q).max() * W / w0 * zoom:.1f} px of the cartoon's edge at {W}×{H}")
    c = Q.mean(1, keepdims=True)
    Q = Q + a.grow * (Q - c) / np.linalg.norm(Q - c, axis=2, keepdims=True)
    Q *= [W / w0, H / h0]
    if a.stabilize:
        Q = (Q - [W / 2, H / 2]) * zoom + [W / 2, H / 2]
    tw = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    # the finished frames come and go through ffmpeg with exact colour conversion: the default (and OpenCV's own reading)
    # rounds YUV↔BGR coarsely, which alone cost 8 dB on the room off the screen (one test take: 50.7 dB exact, 42.3 default).
    # A tagged --base is read by its matrix, so the output is written by the same one and carries its tags (a bt709 test
    # take: 41.5 dB without, 59.3 with); an untagged one goes BT.601 both ways
    sws = ["-sws_flags", "accurate_rnd+full_chroma_int+full_chroma_inp+bitexact"]
    big_cap, colour = None, []
    if a.base:
        st = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height,color_space,color_primaries,color_transfer", "-of", "json",
                                        a.base], capture_output=True, text=True, check=True).stdout)["streams"][0]
        if (st["width"], st["height"]) != (W, H):
            raise SystemExit(f"--base is {st['width']}x{st['height']}, not {W}x{H}")
        cs = st.get("color_space")
        if cs not in (None, "unknown", "bt709", "smpte170m", "bt470bg", "smpte240m", "fcc"):
            raise SystemExit(f"--base is tagged {cs}: screen_fit writes bt709 or BT.601 only")
        if cs not in (None, "unknown"):
            colour = ["-vf", f"scale=out_color_matrix={'bt470' if cs == 'bt470bg' else cs}:flags={sws[1]},format=yuv420p",
                      "-colorspace", cs]
            for k, opt in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc")):
                if st.get(k) not in (None, "unknown", "reserved"):
                    colour += [opt, st[k]]
        big_cap = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-noautorotate", "-i", a.base, *sws, "-f", "rawvideo",
                                    "-pix_fmt", "bgr24",
                                    "-"], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL)   # it stops on a broken pipe when --base runs longer
    # frames go to x264 raw through a pipe: OpenCV's mp4v in between blocked the edges of whatever moves, and the final
    # sharpening lifted the blocks (one test take: «video noise where grandma moves»; 41 dB against the base outside the TV).
    # Written to a part file, renamed only when whole: a failed run leaves the old output as it was
    stem, ext = os.path.splitext(a.out)
    part = stem + ".part" + ext
    vw = None
    try:
        vw = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", str(fps), "-i", "-", "-i", a.room, "-map", "0:v", "-map", "1:a?", *sws, *colour,
                               "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy", part],
                              stdin=subprocess.PIPE)
        jump, covered = [], 0
        for n, f in enumerate(frames):
            if big_cap is not None:
                buf = big_cap.stdout.read(W * H * 3)
                if len(buf) != W * H * 3:
                    raise SystemExit(f"--base: frame {n} missing or not {W}x{H}")
                big = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            else:
                big = cv2.resize(f, (W, H), interpolation=cv2.INTER_LANCZOS4)
            if moves is not None:
                big = cv2.warpAffine(big, moves[n], (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
            t = tframes[min(max(int((n / fps - a.offset) * tfps), 0), len(tframes) - 1)]
            th, tw_ = t.shape[:2]
            M = cv2.getPerspectiveTransform((tw * [tw_, th]).astype(np.float32), Q[n].astype(np.float32))
            warped = cv2.warpPerspective(t, M, (W, H), flags=cv2.INTER_LANCZOS4)
            mask = np.zeros((H * 4, W * 4), np.uint8)                      # 4× supersampled, then down: a clean edge
            cv2.fillConvexPoly(mask, (Q[n] * 4).astype(np.int32), 255, cv2.LINE_AA)
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
            occ = occluder(f, G[n], Qs[n])
            if occ is not None:                                            # the helmet stays in front, with a soft edge
                covered += 1
                occ = cv2.GaussianBlur(cv2.resize(occ, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 2.5)
                if moves is not None:
                    occ = cv2.warpAffine(occ, moves[n], (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                mask = mask * (1 - occ.astype(np.float32)[..., None] / 255)
            out = (warped * mask + big * (1 - mask)).astype(np.uint8)
            if occ is not None:
                # the take draws the TV's dark bottom bezel across the helmet; inside the helmet's width the bezel band is
                # painted over from the helmet around it
                yb = int(round(Q[n][2:, 1].max()))
                on = occ > 127
                rows = np.nonzero(on.any(1))[0]
                if rows.size:
                    low = rows.max()                                       # the cut-out's lowest row, just above the bezel
                    cols = np.nonzero(on[max(low - 3, 0):low + 1].any(0))[0]
                    x0, x1 = int(cols.min()), int(cols.max()) + 1
                    # the dome over the glow is paler and bluer than the same helmet below the bezel: match its colour
                    below = out[yb + 12:yb + 60, x0:x1].reshape(-1, 3).astype(np.float32)
                    below = below[below.mean(1) > 120]
                    if len(below) > 50:
                        dome = out[on].astype(np.float32)
                        md, sd = dome.mean(0), dome.std(0) + 1
                        mr, sr = below.mean(0), below.std(0) + 1
                        fixed = np.clip((dome - md) / sd * sr + mr, 0, 255)
                        a_ = (occ[on].astype(np.float32) / 255)[:, None]
                        out[on] = (fixed * a_ + dome * (1 - a_)).astype(np.uint8)
                    hole = np.zeros((H, W), np.uint8)
                    hole[low - 2:yb + 10, x0:x1] = 255                     # the bezel band across the helmet's width
                    out = cv2.inpaint(out, hole, 9, cv2.INPAINT_TELEA)
            if a.stroke:
                cv2.polylines(out, [np.round(Q[n] * 16).astype(np.int32)], True, (14, 12, 12), max(int(round(a.stroke)), 1),
                              cv2.LINE_AA, 4)
            vw.stdin.write(np.ascontiguousarray(out).tobytes())
            if n:
                jump.append(np.abs(Q[n] - Q[n - 1]).max())
    except BaseException:
        if vw is not None:
            vw.kill()
            vw.wait()
        if os.path.exists(part):
            os.remove(part)
        raise
    finally:
        if big_cap is not None:
            big_cap.kill()
            big_cap.wait()
    vw.stdin.close()
    if vw.wait():
        if os.path.exists(part):
            os.remove(part)
        raise SystemExit("ffmpeg failed to write " + a.out)
    os.replace(part, a.out)
    print(f"{len(frames)} frames; corner jump between frames: mean {np.mean(jump):.1f} px, max {np.max(jump):.1f} px "
          f"at {W}×{H}; corners redrawn in {int(bad.sum())} frames; an edge off the frame, its corners carried, in {carried} frames; something in front of the screen in {covered} frames")


if __name__ == "__main__":
    main()
