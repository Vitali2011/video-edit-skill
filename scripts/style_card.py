#!/usr/bin/env python3
"""style_card — measure a reel's editing style into numbers (a style card), and measure any other reel against a card.

    python3 style_card.py measure ref.mp4 --out card.json [--name "…"] [--source URL]   # the sample → card
    python3 style_card.py compare ours.mp4 card.json [--payoff S] [--save ours.json]     # our file → PASS/FAIL per row

`ve.py style` and `ve.py check --style` call the same code. Run with its libraries (local, free):
    uv run --no-project --python 3.12 --with numpy --with scipy --with librosa --with faster-whisper \
        --with pyobjc-framework-Vision python style_card.py …
Without pyobjc-framework-Vision the caption rows say SKIP; without faster-whisper — the word rows.

What a card holds — rhythm and layout only, never the sample's footage, sound or words to reuse:
    cuts        cut times (ffmpeg scdet, threshold 10 — ffmpeg's own default, «Good values are in the [8.0, 14.0]
                range», ffmpeg.org/ffmpeg-filters.html#scdet), shot lengths, cuts per 10 s
    captions    every caption the frames show (Apple Vision text recognition, 4 frames a second): when it appears and
                goes, its top and height as shares of the frame, words and lines; text on screen the whole reel (a
                credit, a handle) is kept apart as `fixed`
    sound       first sung/spoken word, words a second, pauses ≥ 0.4 s,
                loudness (reported, never copied: ours stays −14 LUFS)
    intro       seconds before the first word — the measured part of «how long before the payoff»; `payoff`
                {t, what} is written by hand from the frames, and compared when both cards have it
"""

import argparse
import difflib
import json
import re
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCDET = 10.0  # ffmpeg default; docs: good values 8–14
OCR_FPS = 4  # frames a second read for captions: a caption's edges ±0.125 s
OCR_W = 540  # px wide frames for OCR (1080 halves; captions ≥ 2 % of the height stay readable)
SAME_TEXT = 0.75  # difflib ratio above which two reads are one caption (OCR flips a letter or two)
MIN_CAPTION = 0.4  # s: a caption on fewer frames is a misread, not a caption
MISS = 4  # frames a caption may go unread and still be the same caption (yellow letters over moving clouds,
# in one sample one caption came out as two, the author's handle as three)
STABLE = 0.93  # mean likeness of a caption's reads to its most common one: drawn captions 0.95–1.0 even yellow
# over moving clouds (one sample), a video model's painted pseudo-text 0.80–0.91 (one of our reels) — an estimate
BAND = 0.08  # of the height: captions whose tops differ less are one band (one place on screen)
FIXED_SHARE = (
    0.8  # a text on screen this share of the reel = a fixed credit, not a caption
)
PAUSE = 0.4  # s between words that counts as a pause
DIP_DARK, DIP_FALL = (
    32.0,
    50.0,
)  # a fade ends at mean luma ≤ 32 (of 255; black is 16) after falling 50+ — an estimate

# Tolerances of `compare`. No vendor publishes these: our decision (an estimate) — wide enough that a reel built from other
# takes can meet them, narrow enough that a viewer sees the difference when one fails (one of our reels against its sample)
TOL = {
    "shot_mean": 0.25,  # ± share of the sample's mean shot length
    "cuts_per_10s": 0.25,  # ± share
    "caption_top": 0.06,  # ± of the frame height, median top of captions
    "caption_height": 0.25,  # ± share of the sample's median text line height
    "caption_hold": 0.30,  # ± share of the sample's median caption time on screen
    "caption_words": 0.40,  # ± share of the sample's median words per caption
    "caption_cover": 0.15,  # ± share of the reel with a caption on screen (absolute)
    "intro": 0.6,  # ± s before the first word
    "length": 0.35,  # ± share — WARN only: our length follows our song
}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path):
    out = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    j = json.loads(out.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    num, den = (s.get("r_frame_rate") or "0/1").split("/")
    if (
        out.returncode
        or not s
        or float(j.get("format", {}).get("duration", 0) or 0) <= 0
        or float(den or 0) == 0
    ):
        sys.exit(f"style_card: cannot read a video stream with a length in {path}")
    return {
        "length": round(float(j.get("format", {}).get("duration", 0)), 2),
        "size": [s.get("width"), s.get("height")],
        "fps": round(float(num) / float(den or 1), 2),
    }


# ---------------------------------------------------------------- cuts


def luma(path):
    """[(t, mean luma)] of every frame (ffmpeg signalstats YAVG)."""
    out = run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vf",
            "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
            "-an",
            "-f",
            "null",
            "-",
        ]
    ).stdout
    ts = [float(t) for t in re.findall(r"pts_time:([\d.]+)", out)]
    ys = [float(y) for y in re.findall(r"YAVG=([\d.]+)", out)]
    return list(zip(ts, ys))


def dips(series, dark=DIP_DARK, fall=DIP_FALL, spread=2):
    """Fades to black: the picture darkens by `fall` or more with `spread`+ frames part way down (a hard cut to black has none) down to `dark` or below, inside
    0.8 s. Returns [(start of the fall, darkest moment)]."""
    out = []
    for i in range(1, len(series) - 1):
        t, y = series[i]
        if y > dark or y > series[i - 1][1] or y > series[i + 1][1]:
            continue
        before = [(tt, yy) for tt, yy in series[:i] if t - 0.8 <= tt]
        if not before:
            continue
        top = max(yy for _, yy in before)
        if top - y < fall:
            continue
        start = max(tt for tt, yy in before if yy >= y + 0.8 * (top - y))
        frames = sum(
            1 for tt, yy in before if tt > start and yy > y + 0.15 * (top - y)
        )  # frames on the way down
        if frames >= spread and not (
            out and (start <= out[-1][1] or t - out[-1][1] < 0.5)
        ):
            out.append((round(start, 2), round(t, 2)))
    return out


def cuts(path, threshold=SCDET):
    """Times of cuts: hard cuts by ffmpeg scdet, and a fade to black as one cut at its darkest frame — scdet does not
    see a fade, its change is spread over many frames (in one sample: luma 144 → 19 over 8 frames at 6 s,
    the turn of the reel, was missed). Returns (times, fades)."""
    err = run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vf",
            f"scdet=threshold={threshold}",
            "-an",
            "-f",
            "null",
            "-",
        ]
    ).stderr
    times = [float(t) for t in re.findall(r"lavfi\.scd\.time:\s*([\d.]+)", err)]
    fades = dips(luma(path))
    for a, b in fades:
        times = [
            t for t in times if not a - 0.1 <= t <= b + 0.4
        ]  # the fade's own edges are not more cuts
        times.append(b)
    return sorted(round(t, 3) for t in times), fades


def shot_stats(times, length):
    edges = [0.0] + [t for t in times if 0.05 < t < length - 0.05] + [length]
    shots = [round(b - a, 3) for a, b in zip(edges, edges[1:]) if b - a > 0]
    return {
        "times": [round(t, 2) for t in edges[1:-1]],
        "count": len(edges) - 2,
        "per_10s": round(10 * (len(edges) - 2) / max(length, 0.1), 2),
        "shot_mean": round(st.mean(shots), 2),
        "shot_median": round(st.median(shots), 2),
        "shot_min": round(min(shots), 2),
        "shot_max": round(max(shots), 2),
        "first_cut": round(edges[1], 2) if len(edges) > 2 else None,
    }


# ---------------------------------------------------------------- captions (Apple Vision)


def ocr_frames(path, fps=OCR_FPS, width=OCR_W):
    """[(t, [(text, top, height, left, width)])] for frames at `fps`; None when Vision is not installed."""
    try:
        import Vision
        from Foundation import NSURL
    except ImportError:
        return None
    out = []
    with tempfile.TemporaryDirectory() as d:
        r = run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-vf",
                f"fps={fps},scale={width}:-2",
                f"{d}/f%05d.png",
            ]
        )
        if r.returncode:
            sys.exit(f"style_card: cannot read frames of {path}: {r.stderr[:300]}")
        for i, f in enumerate(sorted(Path(d).glob("f*.png"))):
            h = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
                NSURL.fileURLWithPath_(str(f)), None
            )
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(0)  # accurate
            req.setUsesLanguageCorrection_(True)
            h.performRequests_error_([req], None)
            boxes = []
            for o in req.results() or []:
                c = o.topCandidates_(1)[0]
                if c.confidence() < 0.5 or len(c.string().strip()) < 2:
                    continue
                b = o.boundingBox()  # normalised, origin bottom-left
                boxes.append(
                    (
                        c.string().strip(),
                        round(1 - b.origin.y - b.size.height, 3),
                        round(b.size.height, 3),
                        round(b.origin.x, 3),
                        round(b.size.width, 3),
                    )
                )
            out.append((round((i + 0.5) / fps, 3), boxes))
    return out


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("’", "'")).strip()


def core(s):
    """The words of a read without a leading one-letter token: a ♪ before a sung line comes out of OCR as «J», «s»,
    «&» and changes from frame to frame."""
    w = s.split()
    if len(w) > 1 and len(w[0]) == 1 and w[0] not in ("I", "A", "a"):
        w = w[1:]
    return norm(" ".join(w))


def blocks(boxes, gap=0.03):
    """OCR lines → caption blocks: lines stacked with a small vertical gap form one caption (a two-line caption)."""
    boxes = sorted(boxes, key=lambda b: b[1])
    out = []
    for b in boxes:
        if (
            out
            and b[1] - (out[-1]["top"] + out[-1]["bottom"]) < gap
            and abs(b[3] + b[4] / 2 - out[-1]["cx"]) < 0.2
        ):
            o = out[-1]
            o["text"] += " " + b[0]
            o["bottom"] = b[1] + b[2] - o["top"]
            o["lines"] += 1
            o["line_h"].append(b[2])
        else:
            out.append(
                {
                    "text": b[0],
                    "top": b[1],
                    "bottom": b[2],
                    "cx": b[3] + b[4] / 2,
                    "lines": 1,
                    "line_h": [b[2]],
                }
            )
    return out


def track_captions(frames, length, fps=OCR_FPS):
    """Per-frame blocks → captions with start and end. Returns (captions, fixed)."""
    open_, done = [], []
    step = 1 / fps
    for t, boxes in frames:
        seen = blocks(boxes)
        still = []
        for c in open_:
            m = next(
                (
                    b
                    for b in seen
                    if abs(b["top"] - c["tops"][-1]) < 0.05
                    and difflib.SequenceMatcher(
                        None, norm(b["text"]), norm(c["text"])
                    ).ratio()
                    >= SAME_TEXT
                ),
                None,
            )
            if m:
                seen.remove(m)
                c["end"] = t + step / 2
                c["tops"].append(m["top"])
                c["line_h"] += m["line_h"]
                c["reads"].append(m["text"])
                c["lines"] = max(c["lines"], m["lines"])
                c["miss"] = 0
                still.append(c)
            elif c.get("miss", 0) < MISS:
                c["miss"] = (
                    c.get("miss", 0) + 1
                )  # not read on this frame: busy footage behind the letters
                still.append(c)
            else:
                done.append(c)
        for b in seen:
            still.append(
                {
                    "t": max(0.0, t - step / 2),
                    "end": t + step / 2,
                    "text": b["text"],
                    "tops": [b["top"]],
                    "line_h": list(b["line_h"]),
                    "reads": [b["text"]],
                    "lines": b["lines"],
                }
            )
        open_ = still
    done += open_
    caps, fixed = [], []
    for c in done:
        dur = c["end"] - c["t"]
        if dur < MIN_CAPTION:
            continue
        cores = [core(r) for r in c["reads"]]
        best = max(set(cores), key=cores.count)
        alike = sum(
            difflib.SequenceMatcher(None, x, best).ratio() for x in cores
        ) / len(cores)
        if alike < STABLE or (len(cores) < 4 and cores.count(best) < 0.6 * len(cores)):
            continue  # a drawn caption reads alike frame to frame; text a video model painted into the picture
            # flickers into new letters (one of our reels: a «THESY SOLI…» sign at 93 %, 0.80–0.91)
        text = next(r for r in c["reads"] if core(r) == best)
        words = best.split()
        row = {
            "t": round(c["t"], 2),
            "end": round(min(c["end"], length), 2),
            "text": text,
            "top": round(st.median(c["tops"]), 3),
            "line_h": round(st.median(c["line_h"]), 4),
            "lines": c["lines"],
            "words": len(words),
        }
        caps.append(row)
    # one text in one place that holds most of the reel — even read with breaks (a small handle over busy footage:
    # in one sample it came out as two «captions» and doubled «captions at once») — is fixed text
    for c in list(caps):
        if c not in caps:
            continue
        same = [
            x
            for x in caps
            if abs(x["top"] - c["top"]) < 0.05
            and difflib.SequenceMatcher(None, core(x["text"]), core(c["text"])).ratio()
            >= SAME_TEXT
        ]
        if sum(x["end"] - x["t"] for x in same) >= FIXED_SHARE * length:
            for x in same:
                caps.remove(x)
            fixed.append(
                dict(c, t=min(x["t"] for x in same), end=max(x["end"] for x in same))
            )
    caps.sort(key=lambda c: c["t"])
    return caps, fixed


def bands(caps):
    """Captions grouped by place on screen: [{top, count, cover_s, items}], the band with the most captions first."""
    out = []
    for c in sorted(caps, key=lambda c: c["top"]):
        if out and c["top"] - out[-1]["tops"][-1] < BAND:
            out[-1]["items"].append(c)
            out[-1]["tops"].append(c["top"])
        else:
            out.append({"items": [c], "tops": [c["top"]]})
    res = [
        {
            "top": round(st.median(b["tops"]), 3),
            "count": len(b["items"]),
            "cover_s": round(sum(c["end"] - c["t"] for c in b["items"]), 2),
            "items": sorted(b["items"], key=lambda c: c["t"]),
        }
        for b in out
    ]
    return sorted(res, key=lambda b: (-b["count"], -b["cover_s"]))


def layers_max(caps):
    """Most captions on screen at once (fixed text not counted)."""
    marks = sorted(
        [(c["t"] + 0.01, 1) for c in caps] + [(c["end"] - 0.01, -1) for c in caps]
    )
    n = top = 0
    for _, d in marks:
        n += d
        top = max(top, n)
    return top


def caption_stats(caps, fixed, length):
    """Numbers of the main band — the place where most captions appear (the lyric line, the spoken words); the other
    bands (a hook plate, a site) are listed, and how many captions share the screen at once is its own number."""
    if not caps:
        return {"count": 0, "fixed": fixed, "bands": [], "layers_max": 0, "items": []}
    bs = bands(caps)
    main = bs[0]["items"]
    cover = np.zeros(int(length * 10) + 1, bool)
    for c in caps:
        cover[int(c["t"] * 10) : int(c["end"] * 10)] = True
    holds = [c["end"] - c["t"] for c in main]
    return {
        "count": len(main),
        "per_10s": round(10 * len(main) / length, 2),
        "first": min(c["t"] for c in caps),
        "hold_median": round(st.median(holds), 2),
        "words_median": st.median(c["words"] for c in main),
        "lines_max": max(c["lines"] for c in main),
        "top_median": round(st.median(c["top"] for c in main), 3),
        "line_height_median": round(st.median(c["line_h"] for c in main), 4),
        "cover": round(float(cover.mean()), 2),
        "layers_max": layers_max(caps),
        "bands": [{k: v for k, v in b.items() if k != "items"} for b in bs],
        "fixed": fixed,
        "items": sorted(caps, key=lambda c: c["t"]),
    }


# ---------------------------------------------------------------- sound


def pcm(path, sr=16000):
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
    )
    return np.frombuffer(out.stdout, np.float32)


def loudness(path):
    err = run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "ebur128",
            "-f",
            "null",
            "-",
        ]
    ).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    return float(m[-1]) if m else None


def words_of(x):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segs, _ = model.transcribe(
        x, word_timestamps=True, condition_on_previous_text=False, vad_filter=False
    )
    return [
        (round(float(w.start), 2), round(float(w.end), 2), w.word.strip())
        for s in segs
        for w in (s.words or [])
    ]


def sound_stats(path, cut_times, length):
    x = pcm(path)
    out = {"loudness_lufs": loudness(path)}
    w = words_of(x) if len(x) else []
    if w is None:
        out["words"] = "SKIP: faster-whisper not installed"
    else:
        pauses = [
            (round(a[1], 2), round(b[0], 2))
            for a, b in zip(w, w[1:])
            if b[0] - a[1] >= PAUSE
        ]
        out.update(
            {
                "first_word": w[0][0] if w else None,
                "word_count": len(w),
                "words_per_s": round(len(w) / length, 2),
                "pauses": pauses,
                "transcript_head": " ".join(t for _, _, t in w)[:160],
            }
        )
    return out


# ---------------------------------------------------------------- card


def measure(path, name=None, source=None, ignore=()):
    """The card of a video. `ignore` = regexes of text that belongs to the picture (a sign, a T-shirt, a logo on a
    wall): OCR reads it like a caption."""
    p = probe(path)
    times, dips = cuts(path)
    closing = {
        b for a, b in dips if b > p["length"] - 1.0
    }  # a fade-out ending the reel is not a cut
    times = [t for t in times if t not in closing]
    c = shot_stats(times, p["length"])
    c["fades_to_black"] = [d for d in dips if 0.05 < d[0] and d[1] < p["length"] - 0.05]
    frames = ocr_frames(path)
    if frames is None:
        caps = "SKIP: pyobjc-framework-Vision not installed"
    else:
        items, fixed = track_captions(frames, p["length"])
        keep = [
            x for x in items if not any(re.search(r, x["text"], re.I) for r in ignore)
        ]
        caps = caption_stats(keep, fixed, p["length"])
    s = sound_stats(path, c["times"], p["length"])
    return {
        "name": name or Path(path).stem,
        "source": source,
        "file": str(path),
        **p,
        "ignore": list(ignore),
        "cuts": c,
        "captions": caps,
        "sound": s,
        "intro": s.get("first_word"),
        "payoff": None,
        "_how": "style_card.py measure; payoff {t, what} — write by hand from the frames (what the reel promises "
        "and when it pays it off); never copy the sample's footage, sound or words",
    }


def row(rows, status, name, msg):
    rows.append((status, name, msg))


def within(ours, theirs, share):
    return (
        theirs is not None
        and ours is not None
        and abs(ours - theirs) <= share * max(abs(theirs), 1e-6)
    )


def moment(p):
    """A payoff written by hand as {t, what} or as a bare second."""
    return {"t": float(p), "what": ""} if isinstance(p, (int, float)) else p


def compare(ours, card):
    """Rows (status, name, message): our measured card against the sample's card."""
    rows = []
    L = TOL
    length_ok = within(ours["length"], card["length"], L["length"])
    row(
        rows,
        "PASS" if length_ok else "WARN",
        "length",
        f"{ours['length']:.1f} s, sample {card['length']:.1f} s (WARN only: our length follows our song)",
    )
    oc, cc = ours["cuts"], card["cuts"]
    for k, label in (("shot_mean", "mean shot"), ("per_10s", "cuts per 10 s")):
        tol = L["shot_mean"] if k == "shot_mean" else L["cuts_per_10s"]
        ok = within(oc[k], cc[k], tol)
        row(
            rows,
            "PASS" if ok else "FAIL",
            label,
            f"{oc[k]} vs sample {cc[k]} (± {int(tol * 100)} %)",
        )
    if cc.get("first_cut") is not None or oc.get("first_cut") is not None:
        a, b = oc.get("first_cut"), cc.get("first_cut")
        ok = a is not None and b is not None and abs(a - b) <= max(0.5, 0.3 * b)
        row(rows, "PASS" if ok else "WARN", "first cut", f"{a} s vs sample {b} s")
    ocap, ccap = ours["captions"], card["captions"]
    if isinstance(ocap, str) or isinstance(ccap, str):
        row(rows, "SKIP", "captions", ocap if isinstance(ocap, str) else ccap)
    elif not ccap["count"]:
        row(
            rows,
            "PASS" if not ocap["count"] else "WARN",
            "captions",
            f"sample has none; ours {ocap['count']}",
        )
    elif not ocap["count"]:
        row(
            rows,
            "FAIL",
            "captions",
            f"sample {ccap['count']} captions; none read in ours",
        )
    else:
        ok = abs(ocap["top_median"] - ccap["top_median"]) <= L["caption_top"]
        row(
            rows,
            "PASS" if ok else "FAIL",
            "caption place",
            f"top at {ocap['top_median']:.0%} of the height vs sample {ccap['top_median']:.0%} (± {L['caption_top']:.0%})",
        )
        for k, label, tol in (
            ("line_height_median", "caption size (line height)", L["caption_height"]),
            ("hold_median", "caption time on screen", L["caption_hold"]),
            ("words_median", "words per caption", L["caption_words"]),
        ):
            ok = within(ocap[k], ccap[k], tol)
            row(
                rows,
                "PASS" if ok else "FAIL",
                label,
                f"{ocap[k]} vs sample {ccap[k]} (± {int(tol * 100)} %)",
            )
        ok = abs(ocap["cover"] - ccap["cover"]) <= L["caption_cover"]
        row(
            rows,
            "PASS" if ok else "FAIL",
            "caption on screen",
            f"{ocap['cover']:.0%} of the reel vs sample {ccap['cover']:.0%}",
        )
        ok = ocap["layers_max"] <= ccap["layers_max"]
        row(
            rows,
            "PASS" if ok else "FAIL",
            "captions at once",
            f"up to {ocap['layers_max']} on screen vs sample {ccap['layers_max']} (besides fixed text)",
        )
        if bool(ocap["fixed"]) != bool(ccap["fixed"]):
            row(
                rows,
                "WARN",
                "fixed text",
                f"ours {len(ocap['fixed'])}, sample {len(ccap['fixed'])} (a credit or handle the whole reel)",
            )
        if ccap["lines_max"] < ocap["lines_max"]:
            row(
                rows,
                "WARN",
                "caption lines",
                f"up to {ocap['lines_max']} lines, sample {ccap['lines_max']}",
            )
    cs = card["sound"]
    heard = [isinstance(x["sound"].get("word_count"), int) for x in (ours, card)]
    if not all(
        heard
    ):  # faster-whisper missing on one side: not measured, never a match
        row(
            rows,
            "SKIP",
            "intro before the first word",
            "words not measured in one of the two (faster-whisper)",
        )
    elif ours.get("intro") is None and card.get("intro") is None:
        row(
            rows, "PASS", "intro before the first word", "no words in either (measured)"
        )
    elif ours.get("intro") is None or card.get("intro") is None:
        row(
            rows,
            "FAIL",
            "intro before the first word",
            f"words in one only: ours {ours.get('intro')}, sample {card.get('intro')} (measured)",
        )
    else:
        ok = abs(ours["intro"] - card["intro"]) <= L["intro"]
        row(
            rows,
            "PASS" if ok else "FAIL",
            "intro before the first word",
            f"{ours['intro']:.1f} s vs sample {card['intro']:.1f} s (± {L['intro']} s)",
        )
    if card.get("payoff") is not None:
        card = dict(card, payoff=moment(card["payoff"]))
    if card.get("payoff") and not ours.get("payoff"):
        row(rows, "SKIP", "payoff", "the card has one; ours not given (--payoff S)")
    if card.get("payoff") and ours.get("payoff"):
        a, b = ours["payoff"]["t"], card["payoff"]["t"]
        ok = abs(a - b) <= max(1.0, 0.25 * b)
        row(
            rows,
            "PASS" if ok else "FAIL",
            "payoff",
            f"{a:.1f} s «{ours['payoff'].get('what', '')}» vs sample {b:.1f} s «{card['payoff'].get('what', '')}»",
        )
    if cs.get("loudness_lufs") is not None:
        row(
            rows,
            "INFO",
            "loudness",
            f"sample {cs['loudness_lufs']} LUFS — not copied: ours stays at the spec's target",
        )
    return rows


def print_card(c):
    cu, ca, s = c["cuts"], c["captions"], c["sound"]
    print(
        f"{c['name']}: {c['length']} s, {c['size'][0]}×{c['size'][1]}, {c['fps']} fps"
    )
    print(
        f"  cuts: {cu['count']} ({cu['per_10s']} per 10 s), shot mean {cu['shot_mean']} s, median "
        f"{cu['shot_median']}, {cu['shot_min']}–{cu['shot_max']} s, first cut {cu['first_cut']} s"
    )
    if isinstance(ca, str):
        print(f"  captions: {ca}")
    elif ca["count"]:
        print(
            f"  captions (main place): {ca['count']} ({ca['per_10s']} per 10 s), first at {ca['first']} s, on screen "
            f"{ca['hold_median']} s each, {ca['words_median']} words, up to {ca['lines_max']} lines, top at "
            f"{ca['top_median']:.0%}, line height {ca['line_height_median']:.1%} of the frame, cover {ca['cover']:.0%}"
        )
        print(
            "  caption places: "
            + ", ".join(f"{b['count']} at {b['top']:.0%}" for b in ca["bands"])
            + f" (numbers above are of the first); up to {ca['layers_max']} on screen at once"
        )
        for f in ca["fixed"]:
            print(f"  fixed text (whole reel): «{f['text']}» top {f['top']:.0%}")
        for it in ca["items"]:
            print(
                f"    {it['t']:6.2f}–{it['end']:6.2f}  top {it['top']:.0%}  h {it['line_h']:.1%}  {it['text']}"
            )
    else:
        print("  captions: none read")
    if "first_word" in s:
        print(
            f"  sound: first word {s['first_word']} s, {s['words_per_s']} words/s, pauses ≥{PAUSE} s: "
            f"{len(s['pauses'])}, loudness {s['loudness_lufs']} LUFS"
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("video")
    m.add_argument("--out", required=True)
    m.add_argument("--name")
    m.add_argument("--source")
    m.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="regex of text that is part of the picture",
    )
    c = sub.add_parser("compare")
    c.add_argument("video")
    c.add_argument("card")
    c.add_argument(
        "--payoff", type=float, help="our payoff second, when the card has one"
    )
    c.add_argument("--save", help="also write our measured card here")
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        card = measure(a.video, a.name, a.source, a.ignore)
        Path(a.out).write_text(json.dumps(card, ensure_ascii=False, indent=1))
        print_card(card)
        print(f"\ncard → {a.out}")
    else:
        sys.exit(cmd_compare(a.video, a.card, a.payoff, a.save))


def against(video, card, payoff=None):
    """(rows, ours): our file measured with the card's own `ignore`, compared with the card. One copy for
    `compare` here and `ve check --style`."""
    ours = measure(video, ignore=card.get("ignore", []))
    if payoff is not None:
        ours["payoff"] = {"t": payoff, "what": "ours"}
    return compare(ours, card), ours


def verdict(rows):
    """The last line and the exit code: a match only when nothing FAILed and nothing was left unmeasured."""
    fails = sum(1 for s, *_ in rows if s == "FAIL")
    skips = sum(1 for s, *_ in rows if s == "SKIP")
    if fails or skips:
        return f"{fails} FAIL, {skips} SKIP (not checked)", 1 if fails else 2
    return "style matches the card", 0


def cmd_compare(video, card_path, payoff=None, save=None):
    card = json.loads(Path(card_path).read_text())
    rows, ours = against(video, card, payoff)
    if save:
        Path(save).write_text(json.dumps(ours, ensure_ascii=False, indent=1))
    print(f"Style of {Path(video).name} against the card «{card['name']}»\n")
    for s, n, msg in rows:
        print(f"{s:5} {n}: {msg}")
    line, code = verdict(rows)
    print(f"\n{line}")
    return code


if __name__ == "__main__":
    main()
