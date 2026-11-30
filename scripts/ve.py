#!/usr/bin/env python3
"""ve — assemble a short vertical video from a take, a song, a spoken line and captions by one spec, and check the FINISHED
file, not the plan it was built from.

    python3 ve.py intake reel/                                             # the two hand-off files → a spec draft
    python3 ve.py render spec.json [--out PATH]                            # spec → the draft mp4
    python3 ve.py check spec.json [--video reel.mp4] [--sheet] [--final]   # the finished file against the spec
    python3 ve.py finish spec.json --out final/reel.mp4                    # 1080×1920 in one encode, checked
    python3 ve.py final final/                                             # the folder handed to the user
    python3 ve.py view video.mp4 [--spec spec.json] [--every 1] [--at S …]  # pages of frames sized for Claude's eyes
    python3 ve.py view video.mp4 --from S --to S --every 0.2 --crop x0,y0,x1,y1   # a part of the frame, zoomed
    python3 ve.py beats song.mp3 [--bpm 120]                               # beat grid of a song (creative-director cuts by it)
    python3 ve.py cuts video.mp4 [--sheet cuts.jpg] [--json]              # cuts and shots of any video (a competitor's hit too)
    python3 ve.py style sample.mp4 --out card.json                         # rare task «edit like this sample»: its style card,
    python3 ve.py style ours.mp4 --card card.json [--payoff S]             #   any file against a card,
    python3 ve.py check spec.json --style card.json [--payoff S]           #   and the card as rows of the check

Run with its libraries (nothing is paid, nothing leaves the machine):
    uv run --no-project --python 3.12 --with numpy --with scipy --with pillow --with librosa \
        --with pyobjc-framework-Vision python ve.py <command> …
pyobjc-framework-Vision (macOS) finds the faces a caption must stay off — `intake`, `check` and `finish` need it, and without it the caption rows FAIL: a gate that cannot be measured is not a pass. librosa is needed only for `beats`.

The spec (JSON, paths relative to the spec's folder; times in seconds of the finished video unless said otherwise):
    size [w, h], fps, end              480×854, 24, length of the video (default: the whole frames of the pieces);
                                       `intake` sets fps to the take's own when it is a whole 24, 25 or 30 (take_fps)
    out                                the draft file `render` writes
    picture [{take, from, to}]         take pieces laid one after another; from/to are seconds of the TAKE. The picture takes
                                       the nearest whole frames and each piece's sound goes under its picture, so the
                                       timeline is a count of frames, not the sum of these seconds
    take_gain_db 0                     the takes' own sound (the line, clicks, laughter) against the song
    take_highpass_hz 0                 cut the takes' sound below this (Seedance lays a low hum under its takes; raised
                                       it muddies the song's bass — 300–400 works for voices). `intake` sets TAKE_HIGHPASS
                                       under a Seedance take, 0 under another model's (take_highpass)
    take_quiet [{t, end, gain_db}]     the takes' own sound lowered where people move and nobody speaks (rustle, steps),
                                       80-ms ramps; gain_db ≤ 0, never over a line (refused: it would lower the line too)
    take_denoise false                 true: the takes' hiss taken out (ffmpeg afftdn, noise floor −40 dB against its
                                       default −50: our choice, set once for the first TV-screen reel and not tuned since)
    look "phone"                       the published picture finished as a phone video (LOOKS below): calmer colour and
                                       coarse grain under the captions, a reel with no enlarged piece a little softer first.
                                       `intake` writes it under a take of another model than Seedance (take_look);
                                       without the key the picture is the take's own (a Seedance take, a cartoon, a clean
                                       graphic). The draft is never touched
    songs [{file, at, song_at, words}] each plays from `at` until the next one's `at`; `song_at` = the song second heard at
                                       `at`; `words` = the word times creative-director hands over (ElevenLabs
                                       `words_timestamps` or [[start, end, word], …]) — the check needs them;
                                       `level` [[t, gain_db], …] — the song's level over the reel, owned by the hand-off
                                       (owned_level): reel seconds, dB linear between the points, rising only, ≤ 0
    sounds [{file, at, from?, to?, gain_db?, steady?}]
                                       a sound laid over everything at `at`: from/to = seconds of its own file, plays once.
                                       The takes' sound off (a voice-over instead): take_gain_db -120. steady: true — a
                                       sound the picture shows playing (the cartoon on the TV of a room take): the check
                                       measures that it holds one level and plays to the closing fade
    crossfade 0.04, fade_out 0.4       overlap of two songs centred on `at`; fade of everything heard at the end
    lines [{text, t, end}]             the spoken lines as the scenario has them and where they sound: the opening before
                                       the song comes in, the hero's line in a pause of the song. Their level is not a
                                       key: `render` sets it once (line_levels) and prints what it set
    safe {top, bottom, side}           the zone captions stay in, shares of the frame: 0.14, 0.35, 0.06 — Meta's guide for
                                       video ads in Reels (facebook.com/business/ads-guide/update/video/instagram-reels),
                                       used for every reel. A spec may only widen it
    fonts {bold, italic, emoji}        optional; macOS Arial and Apple Color Emoji by default
    captions [{t, end, text, kind, y?, size?, x?}]
                                       kind: plate | question (light box), karaoke | line (dark box), bare (white bold with
                                       a dark outline), thought (italic with an outline, «words|emoji»; «|emoji» alone,
                                       `size` = its height); y = top of the text as a share of the height; x = left edge as
                                       a share of the width (thought only; else centred). Together they cover the whole
                                       reel back to back, at most two at once, none on a face;
                                       plate, question and thought hold as long as reading them aloud + 1 s
    screen {cartoon, offset?, ignore?, stabilize?, stroke?}
                                       rare task: a cartoon laid on the empty glowing TV of a room take by `finish`
                                       (screen_fit.py) — references/screen-insert.md
    note, and any key starting with _  free comments. Any other key stops the run: a typo used to be ignored in silence
Loudness is not a key either: every reel gets one constant gain to LOUDNESS with a limiter on each track.
"""

import argparse
import contextlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

SR = 16000                               # analysis sample rate
LOUDNESS = -14.0                         # LUFS of every reel. Our choice: six hit reels of the niche measured at
                                         # −14, ours were −17…−20; no platform publishes a target
AAC_LIFT = 0.9                           # dB the AAC encode lifts a peak by, at most (measured)
TRUE_PEAK = -2.0                         # dBTP the limiters hold, so that TRUE_PEAK + AAC_LIFT stays under the −1 dBTP the
                                         # check allows. At −1.5 the sum was −0.6, and a line over level music came out at
                                         # −0.9 dBTP: the assembler's own file failed its check (one test reel)
LUFS_TOL, PEAK_MAX = 1.0, -1.0           # the check: LOUDNESS ± 1 LUFS, true peak ≤ −1 dBTP (our choice, the same hits)
CUT_FADE = 0.03                          # s of sound faded on each side of a picture cut: a cut mid-wave is a click, 66 dB
                                         # over the rest above 4 kHz (measured)
START_DB, HOLE_DB = -40.0, -45.0         # first 0.5 s louder than this; no 0.5 s quieter than that (reels opened with
                                         # 2–3 s of silence) — but inside a spoken line a pause between words is no hole
FIRST_SECONDS = 3.0                      # s a person speaks in before the song (a project decision: the opening line)
OPENING_GAP_MAX = 0.5                    # s from the end of the opening's voice to the song: the half-second the row «sound
                                         # from the first frame, no silence» counts in. A shorter gap is a breath that row
                                         # allows anywhere; a longer one is a hole room noise can hide from it (a cold
                                         # review: voice 0–1 s, room noise to 3 s, song at 3 s passed). The song may come
                                         # in before the voice ends by LINE_OWNED_TOL only: the hand-off's rounding.
                                         # Judged by song_entry_problem, one function for intake and check. With no
                                         # opening line (`opening: null`) the song opens the reel within it
CUE_DELAY = (0.5, 1.0)                   # s from the touch that starts the song (`song.cue`) to the song. In our
                                         # tests a song right on the touch felt early: 0.5–1 s of delay, then the song
MUSIC_FLOOR = -100.0                     # dB: a half-second of the songs under this is no music (before the song came in)
VOICE_MIN = 6.0                          # dB the line's voice is raised to over the music in 1–4 kHz. Our estimate from two
                                         # lines («Change it.» at +4 the user could barely hear, +8 was fine).
                                         # Under it the check WARNs: the music does not dip under a line (QUIET_LINE);
                                         # under 0, the voice under the music, it FAILs (LOST_LINE)
LINE_HEADROOM = 0.5                      # dB the line is set over VOICE_MIN: the finished file reads a few tenths under
                                         # the separate tracks (AAC, the limiters), and a line at +5.9 would fail its check
LINE_OVER_MAX = 3.0                      # dB the line's loudest 0.5 s may stand over the music's median half-second: at
                                         # +6 the music seemed to break off under an echoing voice (heard in a test reel)
QUIET_LINE = ("the music does not dip under a line (a project rule), the subtitle carries the words; a quieter "
              "pause is creative-director's cut of the song (step 5)")
LOST_LINE = ("the voice is under the music, the line is not heard: a quieter pause (creative-director re-cuts the song, "
             "step 5) or a take with a louder voice (seedance-video)")
LINE_OWNED_TOL = 0.05                    # s a spec's seconds of the scenario line may differ from line_in_take mapped
                                         # through keep (rounding to 0.01 s on both sides); more is a hand edit
TAKE_HIGHPASS = 300                      # Hz: `intake` cuts the takes' sound below this (Seedance's low hum). Our choice from
                                         # the specs set by hand over a month of reels: 300 in all but two — 400 on one,
                                         # 120 under a stage singer's sung voice; a spoken line is understood in 1–4 kHz
CONFIRM_WINDOW = 0.4                     # s around a cut of the take's hand-off (`cuts_in_take`) the detector missed, the
JOIN_WINDOW = 0.1                        # same around a join of pieces (its second is exact): there a scdet peak counts if
CONFIRM_SHARE = 0.5                      # it reaches this share of the detector's threshold (style_card.SCDET, 10) and stays
                                         # under it — over it, the detector would have reported it. Our choice (a test
                                         # reel on a MAGI-2 take): the cut after the blurred overtake scored 9.55, the
                                         # other 17 cuts of its two reels 14.6–42.8, frames away from a cut at most 3.9 (the
                                         # frame beside a found cut up to 6.7 — no candidate is taken that near one, or inside
                                         # a fade's zone); the hand-off's cut seconds sat within 0.01 s of the found ones. 0.4
                                         # is the zone style_card drops after a fade. The detector's own threshold stays for
                                         # every video (`ve cuts`): lowered, flashes would become cuts
JOIN_JUMP = 0.5                          # s (or more) of the take skipped or repeated at a join of one take's pieces to be a
                                         # planned cut: a freeze of repeated one-frame pieces made 12 «cuts» (one test reel)
SONG_END_SLACK = 1.0                     # s: a last song stopping this much or more before the reel's end is a FAIL (a
                                         # test reel's song stopped 5.6 s early, and the user asked why); less is
                                         # creative-director's rounding — take_seconds = enters_at + the cut's length rounded
                                         # up (2.8 + 17.05 s in a 20-s take) — and intake ends the reel with the
                                         # song. The same 1 s as creative-director's `previz.py check`


def take_highpass(sv):
    """TAKE_HIGHPASS under a Seedance take (its low hum), none under another model's: MAGI-2's room sound cut at 300 Hz
    went silent in the first 0.5 s (one test reel). A hand-off without the model is an older Seedance one."""
    return TAKE_HIGHPASS if seedance_take(sv) else 0


def seedance_take(sv):
    """Whether the hand-off's take is Seedance's — by the model it was paid for; a hand-off without one is an older
    Seedance one."""
    spend = sv.get("spend_usd") if isinstance(sv.get("spend_usd"), dict) else {}
    return "seedance" in str(spend.get("model") or "seedance").lower()


def take_look(sv):
    """The look `intake` writes: "phone" under a take of another model, none under a Seedance one. The user saw the
    look on a 480p Seedance reel beside the same reel without it and kept that one as it is (Seedance takes go without
    it); on a 1080p MAGI-2 take they had chosen it."""
    return None if seedance_take(sv) else "phone"


TAKE_FPS = (24, 25, 30)                  # frame rates a take is kept at; any other (23.976, 29.97, 50…) is set to 24


def take_fps(path, own=False):
    """The reel's frame rate from its take: the take's own (its average rate, not the stream's base `r_frame_rate`) when
    it is a whole TAKE_FPS (MAGI-2 gives 25, Seedance 24), else 24. The render resamples the take to the spec's rate, and
    24 under a 25-fps take dropped a frame every second (once fixed by hand). `own`: None instead of 24 for a take
    of another rate (29.97 …), whose spec rate is the editor's call."""
    num, _, den = run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=avg_frame_rate", "-of",
                       "csv=p=0", path]).stdout.strip().strip(",").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):   # no readable video stream: intake has refused such a take already
        fps = 0.0
    whole = round(fps) in TAKE_FPS and abs(fps - round(fps)) < 0.01
    return round(fps) if whole else None if own else 24


FINAL_SIZE = (1080, 1920)                # the published file, our choice: Meta's Reels ads guide recommends 1440×2560 and
                                         # Instagram takes up to 1920 columns, but the takes come at 480p/720p — a bigger
                                         # frame adds no detail, only size and encode time; the user judged this fast
                                         # 1080 finish enough. Drafts stay 480×854: fast, the take's own size
CAPTION_CPS = 20                         # chars/s of one caption. Our choice: 27 was unreadable to the user in a
                                         # test, reels at 16–19 shipped without a complaint
READ_ALOUD_WPM = 183                     # words a minute an adult reads aloud: Brysbaert 2019, «How many words do we read per
                                         # minute?», J. Memory and Language 109 — 183 aloud, 238 silently (CAPTION_CPS is
                                         # about the silent pace)
READ_SPARE = 1.0                         # s on top of reading it aloud: a project rule for slow readers
READ_KINDS = {"plate", "question", "thought"}   # captions read, not heard: hook, question, end plate, thought. Karaoke,
                                         # line and bare carry the song or the spoken line (a style card sets lyrics as bare or
                                         # line; a hook or question keeps its read kind whatever the sample's look — style-card.md) and leave with the sound
CAPTION_HOLE = 0.1                       # s without a caption that still counts as back to back: the render closes it
MAX_LAYERS = 2                           # captions on screen at once. A project rule, from an audit of our reel rules:
                                         # the sung line, a subtitle and a thought at once are not read beside a face
FACE_EVERY = 0.5                         # s between the frames the faces are read on. Our choice: twice a second keeps the
                                         # check at seconds a reel; a face that meets a caption between two samples is seen
                                         # up to 0.5 s late or not at all (a chin under a box at 27.0 s was flagged at 27.5)
                                         # — the frame sheet covers the rest
FACE_MIN = 0.0008                        # share of the frame area; smaller faces are dropped. Our choice: on ten real reels
                                         # it kept every face a caption could cover and dropped background specks
HAIR = 0.45                              # of the face's height added above it for the head top (Vision's box ends at the
                                         # brow), our choice
HEAD_GAP = 0.01                          # of the frame height between a top caption and the highest head under it. Our
                                         # choice: the user wants top captions «right above the heads»; 1 % (19 px
                                         # at 1920) keeps the box off the hair without lifting it to the frame edge
TOP_KINDS = ("plate", "thought", "question")   # the captions `intake` places over the heads
TOO_SMALL = "too small to read on a phone"
PLATE_MIN = 22                           # px at 854 height: the smallest a plate or question may be drawn, after the fit.
                                         # Our choice: 16 and 20 squeezed three lines over a head and a tester could not
                                         # read them on a phone; 22 shipped readable. Shorten or split, not shrink
STEADY_TOL = 1.5                         # dB: a steady sound's gain in any 0.5 s of the file within this of its median — the
                                         # cut the user took held ±0.9; the first ran +11…−26 dB across windows
STEADY_LINE = (-10.0, 6.0)               # dB: a line's loudest half against the steady sound's: WARN below, FAIL above
                                         # (−5 and −2 taken; +11 and +12 — «he shouts over the TV»)
STEADY_MOVES = (-10.0, 0.0)              # dB: the takes' loudest 0.25 s outside lines against the steady sound: WARN above
                                         # the first, FAIL above the second
STEADY_MOVE_WIN = 0.25                   # s: a move between two close lines fits (0.5 s missed a shout-level one)
VIEW_EDGE = 2000                         # px: the long edge Claude Code's Read keeps (measured: 630×4032 shown 313×2000)
VIEW_TOKENS = 4784                       # ⌈w/28⌉×⌈h/28⌉ of one image (vision docs): more is scaled down
SHEET_W = 240                            # px of one frame on a sheet: captions stay readable (they need ~7 px letters)

CAPTION = {  # kind: (size at 854 px height, default top as a share of the height, box fill, text colour)
    "plate": (32, 0.16, (255, 255, 255, 235), (30, 30, 30, 255)),
    "question": (28, 0.16, (255, 255, 255, 235), (30, 30, 30, 255)),
    "karaoke": (26, 0.58, (0, 0, 0, 150), (255, 255, 255, 255)),
    "line": (27, 0.50, (0, 0, 0, 150), (255, 255, 255, 255)),
    "thought": (22, 0.17, None, (255, 255, 255, 255)),
    "bare": (26, 0.50, None, (255, 255, 255, 255)),  # no box: white bold with a dark outline
}
MAC_FONTS = {"bold": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "italic": "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
             "emoji": "/System/Library/Fonts/Apple Color Emoji.ttc"}
LINUX_FONTS = {"bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "italic": "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"}
SPEC_KEYS = {
    "": {"size", "fps", "end", "out", "picture", "take_gain_db", "take_highpass_hz", "take_quiet", "take_denoise", "look", "songs",
         "sounds", "crossfade", "fade_out", "lines", "safe", "fonts", "captions", "screen"},
    "picture": {"take", "from", "to"},
    "songs": {"file", "at", "song_at", "words", "level"},
    "sounds": {"file", "at", "from", "to", "gain_db", "steady"},
    "take_quiet": {"t", "end", "gain_db"},
    "lines": {"text", "t", "end"},
    "captions": {"t", "end", "text", "kind", "y", "size", "x"},
}


# ---------------------------------------------------------------- small tools

def die(msg):
    sys.exit(f"ve: {msg}")


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def pcm(path, ss=0.0, t=None, sr=SR):
    """Mono float64 samples of any audio or video file (silence if it has no sound)."""
    if not has_audio(path):
        return np.zeros(int(round((t if t else max(0.0, duration(path) - ss)) * sr)))
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", f"{ss:.3f}"] if ss > 0 else []) + ["-i", str(path)]
    cmd += (["-t", f"{t:.3f}"] if t else []) + ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode:
        die(f"cannot read {path}: {out.stderr.decode(errors='replace').strip()[:300]}")
    return np.frombuffer(out.stdout, np.float32).astype(np.float64)


def duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path])
    return float(out.stdout.strip() or 0)


def has_audio(path):
    return bool(run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
                     path]).stdout.strip())


def frame_size(path):
    wh = run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0",
              path]).stdout.strip().split(",")[:2]
    return tuple(int(v) for v in wh if v)


def video_length(path):
    """Seconds of the picture alone: the sound of a file may be longer, and then its format duration lies."""
    out = run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=duration", "-of", "csv=p=0", path])
    try:
        return float(out.stdout.strip().strip(","))
    except ValueError:
        return duration(path)


def db(x):
    return 20 * math.log10(max(float(x), 1e-9))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def highpass(x, hz, sr=SR):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, hz / (sr / 2), "high", output="sos"), x)


def speech_band(x):
    """1–4 kHz, where speech is understood: the one band the line and the music are compared in."""
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [1000 / (SR / 2), 4000 / (SR / 2)], "band", output="sos"), x)


def loud_half(x):
    """dB of the loudest half of 50-ms blocks: a level of speech that ignores the gaps between words."""
    n = SR // 20
    bl = sorted(rms(x[i:i + n]) for i in range(0, len(x) - n + 1, n))
    return db(np.mean(bl[len(bl) // 2:])) if bl else -180.0


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBER_WORDS = {str(n): _ONES[n] if n < 20 else _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
                for n in range(100)} | {"100": "one hundred"}   # our table: a caption says «15» for «fifteen»


def norm_words(text):
    """The words of a text, compared as words: lower case, accents folded (NFKD: «José» = «Jose»), curly and modifier
    apostrophes as «'», quotes at a word's edges dropped («'He'll» = «he'll»), 0–100 in digits as words («15» =
    «fifteen»). «we're» and «we are» stay different. The line, its subtitle and the end card's `send_call` all go
    through it."""
    t = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    for q in "’‘ʼ`´":
        t = t.replace(q, "'")
    out = []
    for w in re.sub(r"[^a-z0-9' ]", " ", t).split():
        w = w.strip("'")
        out += NUMBER_WORDS.get(w, w).split() if w else []
    return out


# ---------------------------------------------------------------- the spec

def load_spec(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        die(f"no spec {path}")
    return prepared(json.loads(path.read_text()), path.parent, path.stem)


def prepared(spec, base, stem="reel"):
    """The spec with its defaults and absolute paths; what cannot be assembled is refused here, in words."""
    def p(v):
        return str((base / Path(v).expanduser()).resolve()) if v else v
    spec["_dir"] = str(base)
    for k, v in (("size", [480, 854]), ("fps", 24), ("crossfade", 0.04), ("fade_out", 0.4), ("take_gain_db", 0.0),
                 ("take_highpass_hz", 0), ("take_quiet", []), ("take_denoise", False)):
        spec.setdefault(k, v)
    check_keys(spec)
    meta = {"top": 0.14, "bottom": 0.35, "side": 0.06}
    narrower = [f"{k} {v}" for k, v in spec.get("safe", {}).items() if k in meta and v < meta[k]]
    if narrower:   # a template with top 0.02 put captions under Instagram's buttons and passed its own check
        die(f"safe zone narrower than Meta's ({', '.join(narrower)}; Meta: "
            f"{', '.join(f'{k} {v}' for k, v in meta.items())}): a spec may only widen it — move the caption instead")
    spec["safe"] = {**meta, **spec.get("safe", {})}
    spec["out"] = p(spec.get("out", stem + ".mp4"))
    for k in ("picture", "songs", "sounds", "lines", "captions"):
        spec.setdefault(k, [])
    for piece in spec["picture"]:
        piece["take"] = p(piece["take"])
    for s in spec["songs"] + spec["sounds"]:
        s["file"] = p(s["file"])
        if s.get("words"):
            s["words"] = p(s["words"])
    spec["songs"].sort(key=lambda s: s["at"])
    check_pieces(spec)
    spec["_line_owner"] = owned_line(spec)
    spec["_level_owner"] = owned_level(spec)
    if spec["_line_owner"] and any(not all(k in ln for k in ("t", "end")) for ln, *_ in scenario_lines(spec)):
        die("FAIL  the line's seconds come from the hand-off: " + "; ".join(spec["_line_owner"]))   # nothing to lay
    for ln in spec["lines"]:
        if not all(k in ln for k in ("text", "t", "end")) or ln["end"] - ln["t"] < 0.1:
            die(f"line {ln}: needs text, t and end, with at least 0.1 s between them")
    for c in spec["captions"]:
        if c.get("kind", "plate") not in CAPTION:
            die(f"caption «{c['text'][:30]}»: kind «{c.get('kind')}» unknown (one of {', '.join(CAPTION)})")
        if "x" in c and c.get("kind", "plate") != "thought":
            die(f"caption «{c['text']}»: `x` places a thought caption only; the other kinds are centred")
        if c.get("kind") == "thought" and "\n" in c["text"]:
            die(f"caption «{c['text']}»: a thought caption is one line; «\\n» breaks the other kinds")
    if "screen" in spec:
        sc = spec["screen"]
        bad = sorted(set(sc) - {"cartoon", "offset", "ignore", "stabilize", "stroke"})
        if bad or "cartoon" not in sc:
            die(f"screen: needs cartoon; knows cartoon, offset, ignore, stabilize, stroke (got {', '.join(bad) or 'no cartoon'})")
        sc["cartoon"] = p(sc["cartoon"])
        if sc.get("ignore") is not None and len(sc["ignore"]) != 4:
            die("screen.ignore: [x0, y0, x1, y1] in shares of the frame — the box people move in")
    return spec


SCENARIO_LINES = (("opening", "opening_in_take"), ("line", "line_in_take"))   # the scenario's spoken lines: the opening
                                         # in the first seconds, before the song, and the hero's line in a pause of the song
                                         # (none or null in a reel without one) — each with its seconds in the take's hand-off


def scenario_lines(spec):
    """[(spec entry, hand-off key, take hand-off key)] of the scenario's lines in the spec (`_handoff.opening`,
    `_handoff.line`, matched by their words), the opening first."""
    h, out = spec.get("_handoff") or {}, []
    for key, sv_key in SCENARIO_LINES:
        want = h.get(key)
        ln = next((ln for ln in spec["lines"] if want and all(ln is not o[0] for o in out) and
                   set(norm_words(want)) <= set(norm_words(ln.get("text", "")))), None)
        if ln is not None:
            out.append((ln, key, sv_key))
    return out


def opening_line(spec):
    """The spec's entry for the scenario's opening, or None."""
    return next((ln for ln, key, _ in scenario_lines(spec) if key == "opening"), None)


def owned_line(spec):
    """The scenario lines' seconds have one owner, the take's hand-off: `opening_in_take` and `line_in_take` of
    <reel>/handoff-sv.json mapped through its `keep` into the reel's seconds. They are set into the spec's entries here,
    for render and check alike; an entry that says other seconds (more than LINE_OWNED_TOL) is a hand edit → [the problem,
    in words]. A hand-edited spec.lines passed «line in the song's pause» while the voice sounded elsewhere (a cold
    review)."""
    found = scenario_lines(spec)
    if not found:
        return []
    owner = Path(spec["_dir"]).parent / "handoff-sv.json"
    bad = []
    for ln, key, sv_key in found:
        how = "`sv handoff … --line-at T0-T1`" if key == "line" else f"`sv handoff` ({sv_key})"
        try:
            sv = json.loads(owner.read_text())
            lt, keep = sv[sv_key], [tuple(k) for k in sv["keep"]]
            t0, t1 = take_to_reel(keep, lt["t"]), take_to_reel(keep, lt["end"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            bad.append(f"the line «{ln['text'][:30]}»: its seconds come from the take's hand-off, and {owner} gives none "
                       f"({type(e).__name__}: {e}) — seedance-video {how}, then `ve intake`")
            continue
        if t0 is None or t1 is None:
            bad.append(f"the line's voice {lt['t']}–{lt['end']} s of the take is outside the kept seconds {keep} — "
                       f"seedance-video {how}, then `ve intake`")
            continue
        t0, t1 = round(t0, 2), round(t1, 2)
        if "t" in ln and "end" in ln and max(abs(ln["t"] - t0), abs(ln["end"] - t1)) > LINE_OWNED_TOL:
            bad.append(f"the spec says {ln['t']:.2f}–{ln['end']:.2f} s, the take's hand-off {t0:.2f}–{t1:.2f} s — the "
                       f"hand-off owns these seconds ({sv_key}): seedance-video {how}, then `ve intake`; not an edit of "
                       "the spec")
        ln["t"], ln["end"] = t0, t1
    return bad


def owned_level(spec):
    """The song's level has one owner, creative-director's `song.level` in <reel>/handoff-cd.json: it is set into the
    spec's entry of that song here, for render and check alike, and never written by intake. A spec whose song carries
    another level is a hand edit → [the problem, in words], as with the line's seconds."""
    if not spec["songs"]:
        return []
    reel = Path(spec["_dir"]).parent
    try:
        song = json.loads((reel / "handoff-cd.json").read_text()).get("song") or {}
    except (OSError, ValueError, AttributeError):
        song = {}
    want, mine = song.get("level"), str((reel / song["file"]).expanduser().resolve()) if song.get("file") else None
    bad = []
    if want is not None and not any(s["file"] == mine for s in spec["songs"]):   # a copy of the song played no knob
        bad.append(f"the hand-off's song.level belongs to {Path(mine).name if mine else 'its song'}, and no song of the "
                   "spec is that file — the level would be lost: the song comes from the hand-off (`ve intake` again)")
    for s in spec["songs"]:
        own = want if s["file"] == mine else None
        if "level" in s and s["level"] != own:
            bad.append(f"{Path(s['file']).name} level {s['level']!r}, the hand-off's song.level {own!r} — the song's "
                       "level is creative-director's: change song.level there, then `ve intake`")
        elif own is not None:
            if level_problem(own):
                bad.append(f"creative-director song: {level_problem(own)}")
            else:
                s["level"] = own
    return bad


def check_keys(spec):
    """A key ve does not know stops the run with the list of those it knows: `take_gain` or `fade_in` used to pass in silence
    and the video came out without them. A change of speed is such a key: a retimed take looked unnaturally slow."""
    for group, known in SPEC_KEYS.items():
        for item in [spec] if not group else spec.get(group, []):
            bad = sorted(k for k in item if k not in known and k != "note" and not k.startswith("_"))
            if bad:
                die(f"unknown {'key' if len(bad) == 1 else 'keys'} {', '.join(bad)} in {group or 'the spec'}: ve would ignore "
                    f"{'it' if len(bad) == 1 else 'them'}. Known here: {', '.join(sorted(known))}")


def check_pieces(spec):
    """A piece that runs backwards or holds no whole frame, refused in words; `end` is the pieces' frames unless the spec says."""
    fps, frames = spec["fps"], 0
    for i, piece in enumerate(spec["picture"], 1):
        d = piece["to"] - piece["from"]
        if piece["from"] < 0 or d <= 0:
            die(f"piece {i} of the picture: from {piece['from']} to {piece['to']} — from must be ≥ 0 and before to")
        n = round(piece["to"] * fps) - round(piece["from"] * fps)
        if n < 1:
            die(f"piece {i} of the picture is {d:.3f} s, shorter than one frame at {fps:g} fps")
        frames += n
    spec.setdefault("end", frames / fps)


def laid_out(spec):
    """Where the render puts each piece: `cut`, the second its picture starts, `plan`, the same by the sum of seconds, and
    `sound`, the second its sound starts. The picture can only take whole frames, so the timeline is a count of frames. The
    sound keeps its exact seconds and goes where it belongs against that picture: laid end to end it drifted, 92 ms on twelve
    pieces of 1.30 s, and rounding its ends lost clicks beside a cut. The first piece cannot start before zero, so its sound
    may run under half a frame behind its picture. A piece that continues its take goes on from the sound before it."""
    fps, frames, plan, out = spec["fps"], 0, 0.0, []
    for piece in spec["picture"]:
        first = round(piece["from"] * fps)
        cut = frames / fps
        sound = max(0.0, cut + piece["from"] - first / fps)
        if out and (out[-1]["take"], out[-1]["to"]) == (piece["take"], piece["from"]):
            sound = out[-1]["sound"] + out[-1]["to"] - out[-1]["from"]
        out.append({**piece, "cut": cut, "plan": plan, "sound": sound})
        frames += round(piece["to"] * fps) - first
        plan += piece["to"] - piece["from"]
    return out


def validate(spec):
    """What can be refused before a render, in words: a piece past the end of its take used to give a short picture under a
    full-length sound."""
    fps = spec["fps"]
    for i, piece in enumerate(spec["picture"], 1):
        if not os.path.exists(piece["take"]):
            die(f"piece {i} of the picture: no file {piece['take']}")
        have = video_length(piece["take"])
        if piece["to"] > have + 1 / fps:
            die(f"piece {i} of the picture ends at {piece['to']:.2f} s, its take {Path(piece['take']).name} has {have:.2f} s of "
                "picture: shorten the piece")
    if spec["picture"]:
        total = sum(round(p["to"] * fps) - round(p["from"] * fps) for p in spec["picture"]) / fps
        if spec["end"] > total + 0.5 / fps:
            die(f"end {spec['end']:.2f} s is past the picture, {total:.2f} s: add a piece or lower end")
    for s in spec["songs"] + spec["sounds"]:
        if not os.path.exists(s["file"]):
            die(f"no file {s['file']}")
    for s in spec["sounds"]:
        if s["at"] >= spec["end"]:
            die(f"sound {Path(s['file']).name} at {s['at']:.2f} s is past the end, {spec['end']:.2f} s: it would never be heard")
        if "steady" in s and not isinstance(s["steady"], bool):
            die(f"sound {Path(s['file']).name}: steady is true or false, not {s['steady']!r}")
        if s.get("steady") and steady_stop(spec, s) < steady_until(spec) - 0.05:
            die(f"steady sound {Path(s['file']).name} stops at {steady_stop(spec, s):.2f} s, before the end "
                f"({steady_until(spec):.2f} s before the closing fade): the TV would go silent — a longer clip, an earlier "
                "from, or a shorter video")
    for q in spec["take_quiet"]:
        if not all(k in q for k in ("t", "end", "gain_db")):
            die(f"take_quiet {q}: needs t, end and gain_db")
        if q["end"] <= q["t"] or q["gain_db"] > 0:
            die(f"take_quiet {q}: end after t, and gain_db ≤ 0 (it lowers the take where people move)")
        for ln in spec["lines"]:   # with its 80-ms ramps: a take_quiet ending on a line's start lowered its first word
            if q["t"] - 0.08 < ln["end"] and ln["t"] < q["end"] + 0.08:
                die(f"take_quiet {q['t']}–{q['end']} s overlaps the line «{ln['text'][:30]}» (with its 80-ms ramps): it "
                    "would lower the line too")
    if not isinstance(spec["take_denoise"], bool):
        die(f"take_denoise is true or false, not {spec['take_denoise']!r}")
    if spec.get("look") not in (None, *LOOKS):
        die(f"look is {' or '.join(repr(k) for k in LOOKS)}, or no key at all (the take's own picture), not {spec['look']!r}")


def song_spans(spec):
    """(entry, start, stop) of each song entry on the timeline."""
    songs, end = spec["songs"], spec["end"]
    return [(s, s["at"], songs[i + 1]["at"] if i + 1 < len(songs) else end) for i, s in enumerate(songs)]


def song_stop(spec):
    """(the second the last song's file stops, the seconds of reel left after it), or None when there is no song or it
    plays to the reel's last frame."""
    spans = song_spans(spec)
    if not spans:
        return None
    s, a, b = spans[-1]
    stop = a + duration(s["file"]) - s["song_at"]
    return (stop, b - stop) if stop < b - 1 / spec["fps"] else None


def song_end(spec, intake=False):
    """How the last song meets the reel's end: None — it plays to the last frame; ("trim", end) — it stops less than
    SONG_END_SLACK before (creative-director's rounding: take_seconds = enters_at + the cut's length, rounded up), and
    the reel can end on the song's last whole frame with the closing fade over no sung word; ("short", words) or
    ("held", words) — a FAIL: the song stops SONG_END_SLACK or more before the end (a test reel's cut stopped 5.6 s
    early on its held «bad.», at full level — cut_song.py ends a cut in 10 ms — and the user asked why it does not play
    on), or it would be trimmed onto a sung word the closing fade cuts. `intake`: the spec is not the editor's
    yet, so the way out is a re-cut or a shorter `keep`, not `end`."""
    left = song_stop(spec)
    if not left:
        return None
    stop, gap = left
    if gap >= SONG_END_SLACK:
        return ("short", f"the song stops at {stop:.2f} s, the reel ends at {spec['end']:.2f} s — {gap:.1f} s without it: "
                         "creative-director cuts the song to the reel's length (the same song's instrumental ending joined "
                         "on a bar), or " + ("seedance-video hands over a shorter `keep`" if intake else
                                             f"the reel ends with the song (`end` at {stop:.2f} or a shorter `keep`)"))
    trim = round(math.floor(stop * spec["fps"] + 1e-6) / spec["fps"], 4)
    held = sung_under(spec, trim - spec["fade_out"], stop) if spec["fade_out"] else []
    if held:
        return ("held", f"the cut song ends on a sung word: {held[-1]} sounds into the closing fade "
                        f"{trim - spec['fade_out']:.2f}–{trim:.2f} s of a reel ended with the song at {stop:.2f} s, "
                        f"{gap:.2f} s before the take's end — creative-director re-cuts the song with a tail (cut_song.py "
                        "with the song's instrumental ending)")
    return ("trim", trim)


def level_problem(level):
    """Words for a song `level` that cannot be laid, else None: [[second of the reel, gain dB], …], the seconds rising,
    every gain ≤ 0 (0 = the song as cut) and none lower than the one before: the level only rises — a knob turned up.
    A fall lowers the music under what comes after it; under a hero's line that is the dip the project's rule forbids
    (a cold review)."""
    num = (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool))
    if not (isinstance(level, list) and level and all(isinstance(p, list) and len(p) == 2 and all(map(num, p))
                                                      for p in level)):
        return f"level {level!r} — [[second of the reel, gain dB], …]"
    if any(b[0] <= a[0] for a, b in zip(level, level[1:])):
        return f"level {level!r} — its seconds rise point by point: a change in no time is a click, give it a ramp"
    if any(p[1] > 0 for p in level):
        return (f"level {level!r} — gains ≤ 0 dB: 0 is the song as cut; louder at the knob is quieter before it (the "
                "reel's loudness is set after)")
    if any(b[1] < a[1] for a, b in zip(level, level[1:])):
        return (f"level {level!r} — the level only rises (a knob turned up): a fall dips the music under what follows; "
                "a quiet pause for a line is the song's cut, not a level")
    return None


def song_gain(s, t):
    """The factor a song entry plays at, at reel seconds t (an array): its `level` in dB, linear between the points and
    held before the first and after the last — the level as heard, for render and check alike."""
    lv = s.get("level")
    return 10 ** (np.interp(t, [p[0] for p in lv], [p[1] for p in lv]) / 20) if lv else np.ones_like(t)


def level_expr(level):
    """The same as an ffmpeg volume expression of t, the reel second."""
    e = f"{level[-1][1]}"
    for (a, ga), (b, gb) in reversed(list(zip(level, level[1:]))):
        e = f"if(lt(t,{b}),{ga}+({gb - ga})*(t-{a})/{b - a},{e})"
    return f"pow(10,if(lt(t,{level[0][0]}),{level[0][1]},{e})/20)"


def song_words(entry):
    """[(start, end, word)] in song seconds from the words file; [] when there is no file or it holds none."""
    if not entry.get("words"):
        return []
    d = json.loads(Path(entry["words"]).read_text())
    if isinstance(d, dict):
        d = d.get("words_timestamps") or d.get("words") or []
    out = []
    for w in d:
        if isinstance(w, dict):
            st = w.get("start_ms", w.get("start", 0) * 1000) / 1000
            en = w.get("end_ms", w.get("end", 0) * 1000) / 1000
            out.append((st, en, w.get("word") or w.get("w") or w.get("text", "")))   # "w": creative-director words.json
        else:
            out.append((float(w[0]), float(w[1]), str(w[2])))
    return out


def sung_under(spec, t0, t1):
    """The words sung inside t0–t1 of the video, as «word@second»; None when a song playing there has no words to read."""
    out = []
    for s, a, b in song_spans(spec):
        if a < t1 and b > t0:
            words = [(a + w0 - s["song_at"], a + w1 - s["song_at"], w) for w0, w1, w in song_words(s)]
            if not words:
                return None
            out += [f"{w}@{w0:.1f}" for w0, w1, w in words if a <= w0 < b and w1 > t0 and w0 < t1]
    return out


def placed(x, off, n):
    """Samples x laid on a timeline of n samples so that its second t plays x's second t + off."""
    out, a = np.zeros(n), int(round(off * SR))
    s0, d0 = max(0, a), max(0, -a)
    m = max(0, min(len(x) - s0, n - d0))
    out[d0:d0 + m] = x[s0:s0 + m]
    return out


def take_audio_on_timeline(spec, n):
    """The takes' own sound laid on the timeline as the render lays it (no gain)."""
    out = np.zeros(n)
    for piece in laid_out(spec):
        seg = pcm(piece["take"], piece["from"], piece["to"] - piece["from"])
        a = int(round(piece["sound"] * SR))
        m = max(0, min(len(seg), n - a))
        out[a:a + m] = seg[:m]
    return out


def songs_on_timeline(spec, n, heard=True):
    """Each song entry's samples where it plays, one array per entry, at the level heard (its `level`, as the render
    lays it) or, `heard` False, as cut."""
    out, raws, tt = [], {}, np.arange(n) / SR
    for s, a, b in song_spans(spec):
        x = placed(raws.setdefault(s["file"], pcm(s["file"])), s["song_at"] - a, n) * (song_gain(s, tt) if heard else 1)
        x[:int(a * SR)], x[int(b * SR):] = 0, 0
        out.append(x)
    return out


def sound_on_timeline(s, n):
    st = s.get("from", 0)
    return placed(pcm(s["file"], st, (s["to"] - st) if s.get("to") else None), -s["at"], n)


def steady_sounds(spec):
    return [s for s in spec["sounds"] if s.get("steady")]


def steady_until(spec):
    """Where a steady sound must still play: the start of the closing fade (the fade itself is meant)."""
    return spec["end"] - spec["fade_out"] if spec["fade_out"] else spec["end"]


def steady_stop(spec, s):
    """The video second a sound stops — by its file, not by the spec: `to` past the file's end does not make it play on."""
    dur = duration(s["file"])
    return s["at"] + min(s.get("to") or dur, dur) - s.get("from", 0)


# ---------------------------------------------------------------- the spoken line's level

def line_levels(spec):
    """For each line {gain_db, over_db}: the gain its voice gets and where that puts the voice (dB over the music in
    1–4 kHz, or against the steady sound; None when there is nothing to measure). Worked out once from the separate
    tracks, so `render` and `check` get the same numbers and nobody turns a knob.
    A song reel: the voice is raised until it stands VOICE_MIN over the music, but its loudest 0.5 s no further than
    LINE_OVER_MAX over the music's median half-second. The music is never lowered under a line (a project rule): a
    line the gain cannot bring to VOICE_MIN stays where the ceiling leaves it, and the check says so.
    A screen reel (a steady sound, no song): the line is brought inside STEADY_LINE with 3 dB to spare."""
    if not spec["lines"]:
        return []
    n = int(round(spec["end"] * SR))
    voice = take_audio_on_timeline(spec, n) if spec["picture"] and spec["take_gain_db"] > -60 else np.zeros(n)
    if spec["take_highpass_hz"]:
        voice = highpass(voice, spec["take_highpass_hz"])
    voice = voice * 10 ** (spec["take_gain_db"] / 20)
    spans = [(int(ln["t"] * SR), int(ln["end"] * SR)) for ln in spec["lines"]]
    nothing = {"gain_db": 0.0, "over_db": None}
    out = []
    if spec["songs"]:
        music = sum(songs_on_timeline(spec, n))
        # the median of the half-seconds the music plays in: the opening before the song is no music, and counted it
        # would sink the median and with it the ceiling of every line (a 3-s opening of a 4-s reel muted itself). Of the
        # songs as cut: a quiet stretch before a knob sank the ceiling of every line (a cold review: −13 dB, FAIL)
        cut = sum(songs_on_timeline(spec, n, heard=False))
        halves = [db(rms(cut[i:i + SR // 2])) for i in range(0, n - SR // 2 + 1, SR // 2)]
        median = float(np.median([h for h in halves if h > MUSIC_FLOOR] or halves or [-180.0]))
        for a, b in spans:
            v = voice[a:b]
            if rms(v) < 1e-6:
                out.append(nothing)
                continue
            w = min(len(v), SR // 2)
            loudest = max(db(rms(v[i:i + w])) for i in range(0, len(v) - w + 1, SR // 20))
            if rms(music[a:b]) < 1e-6:   # no music under it (the opening): nothing to stand over, only the ceiling holds
                out.append({"gain_db": round(min(0.0, median + LINE_OVER_MAX - loudest), 2), "over_db": None, "alone": True})
                continue
            over = db(rms(speech_band(v))) - db(rms(speech_band(music[a:b])))
            gain = round(min(max(VOICE_MIN + LINE_HEADROOM - over, 0.0), median + LINE_OVER_MAX - loudest), 2)
            out.append({"gain_db": gain, "over_db": round(over + gain, 1)})
    elif steady_sounds(spec):
        screen = loud_half(sum(sound_on_timeline(s, n) * 10 ** (s.get("gain_db", 0) / 20) for s in steady_sounds(spec)))
        lo, hi = STEADY_LINE[0] + 3, STEADY_LINE[1] - 3
        for a, b in spans:
            v = loud_half(voice[a:b]) - screen
            gain = round(hi - v if v > hi else lo - v if v < lo else 0.0, 2)
            out.append({"gain_db": gain, "over_db": round(v + gain, 1)})
    return out or [nothing for _ in spans]


def level_words(spec, ln, lv):
    head = f"line «{ln['text'][:30]}»: "
    if lv.get("alone"):
        return head + f"gain {lv['gain_db']:+.1f} dB — no music under it (before the song comes in)"
    if lv["over_db"] is None:
        return head + ("no voice in the takes' sound there — its level is not set" if spec["songs"] else
                       "gain +0.0 dB — no song and no steady sound to set it against")
    if spec["songs"]:
        return head + f"gain {lv['gain_db']:+.1f} dB — voice {lv['over_db']:+.1f} dB over the music in 1–4 kHz"
    return head + f"gain {lv['gain_db']:+.1f} dB — voice {lv['over_db']:+.1f} dB against the steady sound's speech"


# ---------------------------------------------------------------- beats

BEAT_GRID = """
import sys, numpy as np
try:
    import librosa
except ImportError:
    print("none"); sys.exit()
y, sr = librosa.load(sys.argv[1], sr=22050, mono=True)
t, b = librosa.beat.beat_track(y=y, sr=sr, start_bpm=float(sys.argv[2]), units="time", trim=False)
print(len(y) / sr, float(np.atleast_1d(t)[0]), *(float(x) for x in b))
"""
NUMBA_CACHE = Path.home() / ".cache" / "video-edit" / "numba"


def cmd_beats(a):
    """Tempo and beat times by librosa, in a process of its own with the skill's own numba cache: librosa keeps its compiled
    code in numba's cache beside the package, shared by every uv environment, and a broken entry there killed the run with
    SIGSEGV and no output. A crash now stops with words.
    trim=False: by default beat_track trims «leading/trailing beats with weak onsets» (librosa.org/doc/latest/generated/
    librosa.beat.beat_track.html), and where a song thins out that is half of it — the grid of a 55-s song stopped at
    29.58 s, and creative-director cuts its seams by this grid to the end of the song."""
    bpm = a.bpm
    if not bpm and a.words:
        m = re.search(r"(\d{2,3})\s*BPM", Path(a.words).read_text())
        bpm = float(m.group(1)) if m else None
    NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
    out = run([sys.executable, "-c", BEAT_GRID, a.song, bpm or 120.0],
              env={**os.environ, "NUMBA_CACHE_DIR": os.environ.get("NUMBA_CACHE_DIR", str(NUMBA_CACHE))})
    if out.stdout.strip() == "none":
        die("beats need librosa (uv run … --with librosa)")
    if out.returncode or not out.stdout.strip():
        die(f"beat tracking of {a.song} crashed (exit {out.returncode}): a broken numba cache — run again with "
            f"NUMBA_CACHE_DIR=$(mktemp -d). {(out.stderr or '').strip()[:300]}")
    length, tempo, *beats = (float(t) for t in out.stdout.split())
    print(f"{Path(a.song).name}: {tempo:.1f} BPM, {len(beats)} beats to {beats[-1] if beats else 0:.2f} s of {length:.2f} s "
          "(bars of 4 counted from the first beat — an estimate)")
    for i in range(0, len(beats), 4):
        print(f"  bar {i // 4 + 1:3d}: " + "  ".join(f"{b:6.2f}" for b in beats[i:i + 4]))


# ---------------------------------------------------------------- captions

def fonts_of(spec):
    f = dict(spec.get("fonts", {}))
    for k in ("bold", "italic", "emoji"):
        if not f.get(k):
            f[k] = next((p for p in (MAC_FONTS.get(k), LINUX_FONTS.get(k)) if p and os.path.exists(p)), None)
    return f


def font(path, size):
    from PIL import ImageFont
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)


def wrap(d, text, fnt, maxw):
    """Lines of a caption: a «\n» in the text breaks where it says; otherwise the fewest lines that fit, balanced — the
    narrowest width that still needs no more lines — so no word is left alone on the last one."""
    def greedy(words, w_max):
        lines, cur = [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if d.textlength(t, font=fnt) <= w_max or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        return lines + ([cur] if cur else [])
    out = []
    for part in text.split("\n"):
        words = part.split()
        lines = greedy(words, maxw)
        if len(lines) > 1:
            lo, hi = 0.0, float(maxw)
            while hi - lo > 1:
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if len(greedy(words, mid)) <= len(lines) else (mid, hi)
            lines = greedy(words, hi)
        out += lines
    return out


def emoji_img(ch, h, path):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (40 + 200 * len(ch), 220), (0, 0, 0, 0))  # room for two or more side by side
    ImageDraw.Draw(im).text((10, 10), ch, font=ImageFont.truetype(path, 160), embedded_color=True)
    im = im.crop(im.getbbox())
    return im.resize((max(1, int(im.width * h / im.height)), h), Image.LANCZOS)


def caption_layer(c, spec, W, H):
    """The caption as a full-frame RGBA image, auto-fitted: wrapped inside the safe width, the font shrunk (down to 70%)
    until no line overflows. Drawn with Pillow, so its box is known to the pixel (this ffmpeg has no drawtext). Returns
    (image, notes)."""
    from PIL import Image, ImageDraw
    kind = c.get("kind", "plate")
    base, top_share, fill, color = CAPTION[kind]
    k = H / 854
    size0 = int(round(c.get("size", base) * k))
    safe_w = W * (1 - 2 * spec["safe"]["side"])
    fonts, notes = fonts_of(spec), []
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    top = int(H * c.get("y", top_share))
    if kind == "thought":
        words, _, emo = c["text"].partition("|")
        line = f"*{words.strip()}*" if words.strip() else ""  # «|💔» = emoji alone, sized by `size`
        eh = int(26 * k) if line else size0
        em = emoji_img(emo.strip(), eh, fonts["emoji"]) if emo.strip() and fonts.get("emoji") else None
        if emo.strip() and em is None:
            notes.append("no emoji font: emoji left out")
        gap = 8 * k if line and em else 0
        for size in range(size0, int(size0 * 0.7) - 1, -1):  # one picture of the emoji: its width fits, places, draws
            fnt = font(fonts["italic"], size)
            tw = d.textlength(line, font=fnt) + gap + (em.width if em else 0) + 4 * k
            if tw <= safe_w:
                break
        if size < size0:
            notes.append(f"font {size0}→{size} px to fit")
        x, o = (W - tw) / 2, max(1, int(2 * k))
        if "x" in c:  # left edge as a share of the width, kept inside the side margins
            x = min(max(W * c["x"], W * spec["safe"]["side"]), W * (1 - spec["safe"]["side"]) - tw)
        for dx, dy in ((o, o), (-o, o), (o, -o), (-o, -o), (0, o), (o, 0), (0, -o), (-o, 0)):
            d.text((x + dx, top + dy), line, font=fnt, fill=(0, 0, 0, 210))
        d.text((x, top), line, font=fnt, fill=color)
        if em:
            img.alpha_composite(em, (int(x + d.textlength(line, font=fnt) + gap), top - int(2 * k)))
        return img, notes
    pad = int(14 * k)
    room = safe_w - 2 * pad - 1   # the box is drawn inclusive of its right edge: one pixel wider than bw
    for size in range(size0, int(size0 * 0.7) - 1, -1):
        fnt = font(fonts["bold"], size)
        lines = wrap(d, c["text"], fnt, room)
        if max(d.textlength(s, font=fnt) for s in lines) <= room:
            break
    if size < size0:
        notes.append(f"font {size0}→{size} px to fit")
    if kind in ("plate", "question") and size < round(PLATE_MIN * k):
        notes.append(f"{TOO_SMALL} ({round(size / k)} px at 854, at least {PLATE_MIN}) — shorter text or split it into "
                     "captions one after another")
    lh = int(size * 1.25)
    bw = max(d.textlength(s, font=fnt) for s in lines) + 2 * pad
    x0, y0 = (W - bw) / 2, top - int(9 * k)
    if fill:
        d.rounded_rectangle([x0, y0, x0 + bw, y0 + lh * len(lines) + int(18 * k)], radius=int(12 * k), fill=fill)
    o = max(1, int(round(2 * k)))
    for i, s in enumerate(lines):
        xy = ((W - d.textlength(s, font=fnt)) / 2, top + i * lh)
        if not fill:  # bare: the outline keeps the letters readable over a bright or busy picture
            d.text(xy, s, font=fnt, fill=color, stroke_width=o, stroke_fill=(0, 0, 0, 220))
        else:
            d.text(xy, s, font=fnt, fill=color)
    return img, notes


def read_aloud(text):
    """Seconds a caption must hold: its words read aloud at READ_ALOUD_WPM, plus READ_SPARE. A thought counts only its words
    before «|», not the emoji."""
    return len(text.split("|")[0].split()) * 60 / READ_ALOUD_WPM + READ_SPARE


def caption_holes(captions, end, tol=CAPTION_HOLE):
    """Stretches of 0..end with no caption on screen, longer than tol: [(from, to)]."""
    holes, at = [], 0.0
    for c in sorted(captions, key=lambda c: c["t"]):
        if c["t"] - at > tol:
            holes.append((at, c["t"]))
        at = max(at, c["end"])
    if end - at > tol:
        holes.append((at, end))
    return holes


def caption_timing(captions, end):
    """What of the captions' seconds breaks the reading rules, in words ([] = none) — the row «a caption on screen all the
    time» of the check, and of intake: the hand-off shows all of it before anything is rendered (a test reel under
    these rules passed intake and failed its finished file on a hole, a fast line and a short thought)."""
    bad = []
    holes = caption_holes(captions, end)
    if holes:
        bad.append(f"none at {', '.join(f'{a0:.2f}–{b0:.2f}' for a0, b0 in holes)} s (the next one starts where the last "
                   "ends, or the last one holds)")
    many = [t for t in sorted({c["t"] for c in captions}) if sum(c["t"] <= t < c["end"] for c in captions) > MAX_LAYERS]
    if many:
        bad.append(f"more than {MAX_LAYERS} at once at {', '.join(f'{t:.1f}' for t in many)} s")
    fast = [(c, len(c["text"].split("|")[0]) / max(0.1, c["end"] - c["t"])) for c in captions]
    fast = [f"«{c['text'][:24]}» {cps:.0f}" for c, cps in fast if cps > CAPTION_CPS + 1e-6]   # 16 chars in 3.5 − 2.7 s
    if fast:
        bad.append(f"too fast to read, over {CAPTION_CPS} chars/s: {', '.join(fast)} — a longer window or fewer words")
    short = [(c, c["end"] - c["t"], read_aloud(c["text"])) for c in captions if c.get("kind", "plate") in READ_KINDS]
    short = [f"«{c['text'][:24]}» {held:.1f} s of {need:.1f}" for c, held, need in short if held < need - 0.01]
    if short:
        bad.append(f"shorter than reading it aloud + {READ_SPARE:g} s: {', '.join(short)} — a longer window or fewer words")
    return bad


def caption_windows(captions, end, tol=CAPTION_HOLE):
    """(from, until) of each caption, half-open, so two that meet never share a frame or leave one bare. A gap up to tol
    before the next caption, at the start or at the end is held, not left: a frame lands even in a 0.01-s gap (`between`
    to 2.87 and from 2.88 left frame 69, 2.875 s, without its plate)."""
    starts = sorted(c["t"] for c in captions)
    out = []
    for c in captions:
        until = min((s for s in starts if c["end"] <= s <= c["end"] + tol), default=c["end"])
        out.append((0.0 if c["t"] <= tol else c["t"], end if end - until <= tol else until))
    return out


def measure_captions(spec, W, H):
    """Every caption drawn and measured on its own pixels: [(caption, inside the safe zone, note, image)]."""
    sf = spec["safe"]
    box = (W * sf["side"], H * sf["top"], W * (1 - sf["side"]), H * (1 - sf["bottom"]))
    out = []
    for c in spec["captions"]:
        img, notes = caption_layer(c, spec, W, H)
        bb = img.getchannel("A").getbbox() or (0, 0, 0, 0)
        inside = bb[0] >= box[0] - 0.5 and bb[2] <= box[2] + 0.5 and bb[1] >= box[1] - 0.5 and bb[3] <= box[3] + 0.5
        where = []
        if bb[0] < box[0] - 0.5 or bb[2] > box[2] + 0.5:
            where.append(f"{bb[2] - bb[0]} px wide, safe {box[2] - box[0]:.0f}")
        if bb[1] < box[1] - 0.5:
            where.append(f"top {bb[1]} px above the safe {box[1]:.0f}")
        if bb[3] > box[3] + 0.5:
            where.append(f"bottom {bb[3]} px below the safe {box[3]:.0f} (platform buttons)")
        note = "; ".join(where or [f"{bb[2] - bb[0]}×{bb[3] - bb[1]} px at y {bb[1]}–{bb[3]}"] + notes)
        out.append((c, inside and not any(n.startswith(TOO_SMALL) for n in notes), note, img))
    return out


# ---------------------------------------------------------------- faces

_FACES = {}


def face_boxes(paths):
    """For each image the faces in it as (x0, y0, x1, y1), shares of the frame from its top left, by Apple Vision; None when
    Vision cannot be imported (not macOS, or run without --with pyobjc-framework-Vision)."""
    try:
        import Vision
        from Foundation import NSURL
    except ImportError:
        return None
    out = []
    for p in paths:
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(p)), None)
        req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
        handler.performRequests_error_([req], None)
        boxes = []
        for o in req.results() or []:
            bb = o.boundingBox()                               # shares of the frame, origin at the bottom left
            x0, y0, w, h = bb.origin.x, 1 - bb.origin.y - bb.size.height, bb.size.width, bb.size.height
            if w * h >= FACE_MIN:
                boxes.append((x0, y0, x0 + w, y0 + h))
        out.append(boxes)
    return out


def faces_on_timeline(spec):
    """{video second: [face boxes]} every FACE_EVERY s, read on the CLEAN picture — the take pieces as the render lays
    them: on the finished file a caption would hide the face under it from the detector. One ffmpeg run per piece, kept for
    the life of the process. None without a detector."""
    key = json.dumps([spec["picture"], spec["fps"], spec["end"], spec["size"]])
    if key not in _FACES:
        fps, (W, H) = spec["fps"], spec["size"]
        every, times, paths = FACE_EVERY * fps, [], []
        tmp = Path(tempfile.mkdtemp(prefix="ve-faces-"))
        try:
            for i, piece in enumerate(laid_out(spec)):
                f0, first = round(piece["cut"] * fps), round(piece["from"] * fps)
                stop = min(f0 + round(piece["to"] * fps) - first, round(spec["end"] * fps))
                want = [f for f in (round(k * every) for k in range(math.ceil(f0 / every), math.ceil(stop / every) + 1))
                        if f0 <= f < stop]
                if not want:
                    continue
                pick = "+".join(f"eq(n,{first + f - f0})" for f in want)
                r = run(["ffmpeg", "-v", "error", "-t", piece["to"] + 1, "-i", piece["take"], "-vf",
                         f"fps={fps},select='{pick}',scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
                         "-vsync", "0", tmp / f"p{i:03d}-%04d.png"])
                got = sorted(tmp.glob(f"p{i:03d}-*.png"))
                if r.returncode or len(got) != len(want):
                    die(f"cannot read the picture of {piece['take']} to look for faces: {r.stderr.strip()[:300]}")
                times += [f / fps for f in want]
                paths += got
            boxes = face_boxes(paths) if paths else []
            _FACES[key] = None if boxes is None else dict(zip(times, boxes))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return _FACES[key]


def face_times(faces, t, end):
    """The sampled seconds inside a caption's window; the nearest one when the window holds none."""
    return [x for x in faces if t <= x < end] or sorted(faces, key=lambda x: abs(x - (t + end) / 2))[:1]


def caption_rows(spec, W, H):
    """[(caption, ok, note, seconds on a face)]: every caption drawn at W×H is inside the safe zone and, in every sampled
    frame of its window, clear of the faces (the user found captions on faces in accepted reels the eye check had passed)."""
    faces = faces_on_timeline(spec) if spec["captions"] else {}
    out = []
    for c, inside, note, img in measure_captions(spec, W, H):
        bb = img.getchannel("A").getbbox() or (0, 0, 0, 0)
        x0, y0, x1, y1 = bb[0] / W, bb[1] / H, bb[2] / W, bb[3] / H
        if faces is None:
            out.append((c, False, note + "; no face detector — run with --with pyobjc-framework-Vision", []))
            continue
        on = [t for t in face_times(faces, c["t"], c["end"])
              if any(f[0] < x1 and f[2] > x0 and f[1] < y1 and f[3] > y0 for f in faces[t])]
        if on:
            note += (f"; on a face at {', '.join(f'{t:.1f}' for t in on[:8])}{' …' if len(on) > 8 else ''} s — move it "
                     "(y, x) or cut the text")
        out.append((c, inside and not on, note, on))
    return out


def over_heads(spec):
    """[(caption index, y, highest head top, where)] for the top captions (TOP_KINDS) that have no `y`: the caption's
    box ends HEAD_GAP above the highest head top under its width during its window (the user: top captions sit just above
    the heads, not at the frame edge). No room there inside the safe zone and it goes HEAD_GAP under the lowest face under
    it, if it fits the safe zone clear of the captions with a place; else it stays at the safe top (in one test captions
    lay on the hats of three close-ups). No head under it — the kind's default stays. None without a detector."""
    todo = [i for i, c in enumerate(spec["captions"]) if c.get("kind", "plate") in TOP_KINDS and "y" not in c]
    faces = faces_on_timeline(spec) if todo else {}
    if faces is None:
        return None
    (W, H), out = spec["size"], []
    for i in todo:
        c = spec["captions"][i]
        bb = caption_layer(c, spec, W, H)[0].getchannel("A").getbbox()
        under = [f for t in face_times(faces, c["t"], c["end"]) for f in faces[t]
                 if bb and f[0] * W < bb[2] and f[2] * W > bb[0]]
        if under:
            head, box = min(f[1] - HAIR * (f[3] - f[1]) for f in under), bb[3] - bb[1]
            floor = math.ceil(H * spec["safe"]["top"]) + 1
            top, where = int(H * (head - HEAD_GAP)) - box, "just above the highest head under it"
            if top < floor:
                low = math.ceil(H * (max(f[3] for f in under) + HEAD_GAP))
                fixed = [caption_layer(o, spec, W, H)[0].getchannel("A").getbbox() for j, o in enumerate(spec["captions"])
                         if j not in todo and o["t"] < c["end"] and o["end"] > c["t"]]
                fits = low + box < int(H * (1 - spec["safe"]["bottom"])) and not any(
                    o and o[0] < bb[2] and o[2] > bb[0] and o[1] < low + box and o[3] > low for o in fixed)
                top, where = (low, "under the lowest face under it: no room over the head inside the safe zone") if fits else \
                             (floor, "at the safe top, on the head's top: no room over it or under the face — look at the sheet, "
                                     "set `y` by eye or shorten the caption")
            y = int(H * CAPTION[c.get("kind", "plate")][1]) + top - bb[1]      # the text's top moves as its box does
            out.append((i, round((y + 0.5) / H, 4), head, where))
    return out


# ---------------------------------------------------------------- render

def integrated(wav):
    """EBU R128 integrated loudness of a file, LUFS."""
    st = run(["ffmpeg", "-hide_banner", "-nostats", "-i", wav, "-af", "ebur128", "-f", "null", "-"]).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", st)
    if not m or float(m[-1]) <= -69.9:
        die("the mix is silent: no sound in the takes, no songs, no sounds")
    return float(m[-1])


def window_gain(a, b, ramp):
    """ffmpeg expression: 1 inside [a, b], ramping to 0 over `ramp` outside it."""
    return f"clip(min((t-{a - ramp:.4f})/{ramp},({b + ramp:.4f}-t)/{ramp}),0,1)"


def line_gain(t, end, gain_db, ramp=0.05, pad=0.1):
    """volume filter for a gain over one window of the takes' sound: full from `pad` before it to `pad` after, a ramp on
    each side (a step in the room noise is heard as a click). take_quiet uses it with ramp 0.08 and no pad."""
    return f",volume=volume='1+({10 ** (gain_db / 20):.5f}-1)*{window_gain(t - pad, end + pad, ramp)}':eval=frame"


def track_limiter():
    """A limiter for one track at TRUE_PEAK, at 4× the rate so it sees the peaks between samples. On each track, not on
    the mix alone: there it rides every track with the loudest one (the TV dipped under a child's shout)."""
    return (f"aresample=192000,alimiter=limit={10 ** (TRUE_PEAK / 20):.4f}:attack=0.5:release=20:level=false:latency=true,"
            "aresample=48000")


def audio_graph(spec, first_input, gain=0.0, levels=None):
    """filter_complex for the mix: the takes' sound, the songs and the sounds, each with the one constant `gain` (dB) and its
    own limiter, then a guard limiter on the sum (two tracks each under the true peak can still meet over it). Inputs: the
    takes in picture order first, then one input per song entry, then the sounds. Output label [mix]."""
    levels = line_levels(spec) if levels is None else levels
    X, end = spec["crossfade"], spec["end"]
    parts, labels, stretches = [], [], []
    tail = f",afade=t=out:st={max(0.0, end - spec['fade_out']):.4f}:d={spec['fade_out']}" if spec["fade_out"] else ""
    for i, piece in enumerate(laid_out(spec)):
        if stretches and (stretches[-1]["take"], stretches[-1]["to"]) == (piece["take"], piece["from"]):
            stretches[-1]["to"] = piece["to"]               # a joint inside a take is no cut for its sound
        else:
            stretches.append({**piece, "input": i})
    for i, part in enumerate(stretches):
        d = min(CUT_FADE, (part["to"] - part["from"]) / 2)
        f = f"[{part['input']}:a]atrim={part['from']}:{part['to']},asetpts=PTS-STARTPTS"
        if i:
            f += f",afade=t=in:st=0:d={d:.4f}"
        if i + 1 < len(stretches):
            f += f",afade=t=out:st={part['to'] - part['from'] - d:.4f}:d={d:.4f}"
        # adelay leaves its first frame without a timestamp, and amix then ends the mix there. Milliseconds: it reads a
        # fractional "1.5s" as 1.5 ms
        parts.append(f + f",adelay={part['sound'] * 1000:.3f}:all=1,asetpts=N/SR/TB[ta{i}]")
    if stretches:
        n = len(stretches)
        hp = f",highpass=f={spec['take_highpass_hz']}" if spec["take_highpass_hz"] else ""
        ramps = "".join(line_gain(ln["t"], ln["end"], lv["gain_db"]) for ln, lv in zip(spec["lines"], levels) if lv["gain_db"])
        ramps += "".join(line_gain(q["t"], q["end"], q["gain_db"], ramp=0.08, pad=0.0) for q in spec["take_quiet"])
        if spec["take_denoise"]:
            hp += ",afftdn=nf=-40"
        if ramps:  # 10-ms audio frames: the gain expression is evaluated per frame
            ramps = ",asetnsamples=n=480" + ramps
        # amix can lose the timestamps once its first input ends, and the outer atrim then cuts the sound there: 8 of 400
        # renders under load, 0 of 400 with asetpts after it. The samples are all there
        parts.append("".join(f"[ta{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0:duration=longest,asetpts=N/SR/TB"
                     f"{hp},volume={spec['take_gain_db']}dB{ramps}{tail}[take]")
        labels.append("[take]")
    spans = song_spans(spec)
    for j, (s, a, b) in enumerate(spans):
        pre = X / 2 if j else 0.0
        post = X / 2 if j + 1 < len(spans) else 0.0
        st = s["song_at"] - pre
        dur = (b - a) + pre + post
        f = f"[{first_input + j}:a]atrim=start={max(0.0, st):.4f}:duration={dur:.4f},asetpts=PTS-STARTPTS"
        if st < 0:  # the song starts later than this piece: pad its beginning
            f += f",adelay={int(round(-st * 1000))}:all=1"
        if pre:
            f += f",afade=t=in:st=0:d={X}"
        if post:
            f += f",afade=t=out:st={dur - X:.4f}:d={X}"
        else:
            f += f",afade=t=out:st={max(0.0, dur - spec['fade_out']):.4f}:d={spec['fade_out']}"
        f += f",adelay={int(round((a - pre) * 1000))}:all=1"
        if s.get("level"):   # on the reel's seconds: adelay leaves the first frame without a timestamp, hence asetpts
            f += f",asetpts=N/SR/TB,asetnsamples=n=480,volume=volume='{level_expr(s['level'])}':eval=frame"
        parts.append(f + f",apad=whole_dur={end}[s{j}]")
    if spans:
        parts.append("".join(f"[s{j}]" for j in range(len(spans))) + f"amix=inputs={len(spans)}:normalize=0[music0]")
        labels.append("[music0]")
    for k, s in enumerate(spec["sounds"]):
        cut = f"start={s.get('from', 0)}" + (f":end={s['to']}" if s.get("to") else "")
        parts.append(f"[{first_input + len(spans) + k}:a]atrim={cut},asetpts=PTS-STARTPTS,volume={s.get('gain_db', 0)}dB,"
                     f"adelay={int(round(s['at'] * 1000))}:all=1,apad=whole_dur={end}{tail}[fx{k}]")
        labels.append(f"[fx{k}]")
    if not labels:
        die("nothing to hear: no picture with sound and no songs")
    for i, lab in enumerate(labels):
        parts.append(f"{lab}volume={gain:.3f}dB,{track_limiter()}[g{i}]")
    parts.append("".join(f"[g{i}]" for i in range(len(labels))) + f"amix=inputs={len(labels)}:normalize=0:duration=longest,"
                 f"atrim=duration={end},{track_limiter()}[mix]")
    return ";".join(parts)


def take_inputs(spec):
    """ffmpeg inputs for the takes; a take without sound gets a silent track so the graph stays the same."""
    args = []
    for piece in spec["picture"]:
        if has_audio(piece["take"]):
            args += ["-i", piece["take"]]
        else:
            last = max(p["to"] for p in spec["picture"] if p["take"] == piece["take"])   # joints read the first input only
            args += ["-f", "lavfi", "-t", str(last + 1), "-i", "anullsrc=r=48000:cl=mono"]
    return args


def mix_wav(spec, wav, levels=None):
    """The reel's sound as a wav at LOUDNESS: one constant gain on every track — nothing rides inside the video, which a
    normaliser on the mix does (ffmpeg's loudnorm falls back to its dynamic mode whenever the peaks would pass the limit).
    The tracks' limiters take some loudness back, so the gain is found in a few passes, each the same gain everywhere."""
    levels = line_levels(spec) if levels is None else levels
    ins = take_inputs(spec) + sum([["-i", s["file"]] for s in spec["songs"] + spec["sounds"]], [])
    gain = 0.0
    for k in range(6):
        r = run(["ffmpeg", "-v", "error", "-y"] + ins + ["-filter_complex", audio_graph(spec, len(spec["picture"]), gain, levels),
                                                         "-map", "[mix]", "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", wav])
        if r.returncode:
            die(f"audio mix failed: {r.stderr.strip()[:500]}")
        miss = LOUDNESS - integrated(wav)
        if abs(miss) <= 0.3 or k == 5:   # 0.3 LU: well inside the ±LUFS_TOL the check allows
            break
        gain += miss
    print(f"loudness: one constant gain {gain:+.2f} dB on every track ({LOUDNESS - miss:.1f} LUFS)" +
          (f"; {miss:+.1f} LU off the target: the limiters eat the rest — lower take_gain_db" if abs(miss) > 0.3 else ""))


# The 1080 finish: a take piece goes from its own size straight to FINAL_SIZE — lanczos, and after an enlargement unsharp
# at 0.6 of its default luma amount (chroma 0, ffmpeg's default) takes back the softness of the scale. A take already
# that size is not scaled at all. The fast finish the user judged enough had two more steps, dropped because skin looked
# «plastic»: every piece went through the draft's 480×854 first, so a 1080p MAGI-2
# take was published 6 dB (PSNR) further from itself than from its own 480p copy, and a light hqdn3d before the scale
# smoothed the skin of a 480p Seedance take too (an audit of our reel rules)
SHARPEN = "unsharp=5:5:0.6:5:5:0.0"


def to_frame(take, W, H, final):
    """The filters that fit a take piece to the W×H frame, filling it and cropping the rest: the draft's plain scale, or
    the finish above."""
    if not final:
        return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1"
    w, h = frame_size(take)
    k = max(W / w, H / h)
    if k == 1:
        return f"crop={W}:{H},setsar=1"
    return (f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}" +
            (f",{SHARPEN}" if k > 1 else "") + ",setsar=1")


# The look of a phone video on the published picture, under the captions (they stay clean). A video model's take is too
# clean to pass for one: gloss on the skin, colour louder than life, no sensor noise at all. The user, of
# two looks laid over a whole MAGI-2 take beside the take itself, chose this one and asked for it in every reel;
# having seen it on a Seedance reel, they left Seedance takes without it — take_look)
# over zoom with sharpening, which cut the wrinkles and freckles in. The numbers are that probe's, set by eye
# (variant 8 of that probe): a light blur takes the digital sharpness off — only where no piece was
# enlarged, an enlarged 480p take is soft already; saturation and contrast down; grain drawn at half the frame and
# enlarged, so a grain is two pixels wide and survives the encode, soft-lit into the luma alone. Sharpening is not part
# of it. The grain has a fixed seed: the same spec gives the same file
LOOKS = {"phone": {"soft": "gblur=sigma=0.6", "colour": "eq=saturation=0.86:contrast=0.96", "grain": 36, "opacity": 0.55}}


def look_graph(spec, vin, W, H, fps):
    """The filter chains that lay the spec's look on the picture `vin` of a W×H frame, and the label they end in."""
    k = LOOKS[spec["look"]]
    soft = all(max(W / w, H / h) <= 1 for w, h in (frame_size(p["take"]) for p in spec["picture"]))
    return [f"{vin}{k['soft'] + ',' if soft else ''}{k['colour']},format=yuv420p[lk]",
            f"color=c=gray:s={W // 2}x{H // 2}:r={fps},format=gray,noise=alls={k['grain']}:allf=t+u:all_seed=1,"
            f"scale={W}:{H}:flags=bicubic,format=yuv420p[gr]",
            f"[lk][gr]blend=c0_mode=softlight:c0_opacity={k['opacity']}:shortest=1[look]"], "[look]"


def render(spec, out, notext=False, base=None, final=False):
    """The spec as an mp4 in one encode: the draft at the spec's size, or with `final` the published FINAL_SIZE. `notext`
    and `base` (captions drawn over a finished clean picture, its sound kept) serve the staged finish of a screen reel."""
    fps, end, nt = spec["fps"], spec["end"], len(spec["picture"])
    W, H = frame_size(base) if base else FINAL_SIZE if final else spec["size"]
    if spec["_line_owner"]:
        die("FAIL  the line's seconds come from the hand-off: " + "; ".join(spec["_line_owner"]))
    if spec["_level_owner"]:
        die("FAIL  the song's level comes from the hand-off: " + "; ".join(spec["_level_owner"]))
    if not base:
        validate(spec)
    tmp = Path(tempfile.mkdtemp(prefix="ve-"))
    try:
        layers = []
        for i, (c, ok, note, img) in enumerate([] if notext else measure_captions(spec, W, H)):
            if not ok:
                die(f"caption «{c['text'][:40]}» does not fit: {note}. Shorter text, split into captions one after another, or another y")
            img.save(tmp / f"c{i}.png")
            layers.append(tmp / f"c{i}.png")
        if base:
            cmd, vin, chain = ["ffmpeg", "-v", "error", "-y", "-i", base], "[0:v]", []
        else:
            levels = line_levels(spec)
            for ln, lv in zip(spec["lines"], levels):
                print(level_words(spec, ln, lv))
            mix_wav(spec, tmp / "mix.wav", levels)
            cmd = ["ffmpeg", "-v", "error", "-y"] + sum([["-i", p["take"]] for p in spec["picture"]], []) + ["-i", tmp / "mix.wav"]
            # fps first, then cut by frame number: each piece is exactly its frames, whatever the take's own rate
            chain = [f"[{i}:v]fps={fps},trim=start_pts={round(p['from'] * fps)}:end_pts={round(p['to'] * fps)},"
                     f"setpts=PTS-STARTPTS,{to_frame(p['take'], W, H, final)}[v{i}]" for i, p in enumerate(spec["picture"])]
            chain.append("".join(f"[v{i}]" for i in range(nt)) + f"concat=n={nt}:v=1:a=0[v]")
            vin = "[v]"
        if spec.get("look") and not notext and (final or base):   # once, on the published picture: a screen reel's
            add, vin = look_graph(spec, vin, W, H, fps)           # stages stay clean until the cartoon is on the TV
            chain += add
        n_in = sum(1 for x in cmd if x == "-i")
        for png in layers:
            cmd += ["-loop", "1", "-t", str(end), "-i", png]
        for k, (t0, t1) in enumerate(caption_windows(spec["captions"], end) if layers else []):
            chain.append(f"{vin}[{n_in + k}:v]overlay=0:0:enable='gte(t,{t0})*lt(t,{t1})'[o{k}]")
            vin = f"[o{k}]"
        cmd += ["-filter_complex", ";".join(chain + [f"{vin}format=yuv420p[vout]"]), "-map", "[vout]"]
        cmd += ["-map", "0:a?", "-c:a", "copy"] if base else ["-map", f"{nt}:a", "-c:a", "aac", "-b:a", "192k"]
        # keyframe every half second: YouTube's «Closed GOP. GOP of half the frame rate» (support.google.com/youtube/
        # answer/1722171; x264 is closed by default); Instagram takes «VBR, 25Mbps maximum» (the page in file_row)
        r = run(cmd + ["-c:v", "libx264", "-crf", "18", "-maxrate", "20M", "-bufsize", "40M", "-g", str(max(1, round(fps / 2))),
                       "-r", str(fps), "-t", str(end), "-movflags", "+faststart", out])
        if r.returncode:
            die(f"render failed: {r.stderr.strip()[:800]}")
        print(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cmd_render(a):
    spec = load_spec(a.spec)
    render(spec, Path(a.out).expanduser().resolve() if a.out else Path(spec["out"]))


# ---------------------------------------------------------------- frames for the eye

def page_grid(tw, th, cols=None):
    """(columns, rows) of tiles on a page Claude sees pixel for pixel: within the long edge Read keeps and the token budget
    of one image (an oversized sheet is scaled as a whole: 14 rows of 160-px frames reached the eyes at 79 px each)."""
    cols, rows = cols or max(1, VIEW_EDGE // tw), max(1, VIEW_EDGE // th)
    while rows > 1 and math.ceil(cols * tw / 28) * math.ceil(rows * th / 28) > VIEW_TOKENS:
        rows -= 1
    return cols, rows


def sheet(video, tiles, out, width=SHEET_W, crop=None, cols=None):
    """Frames at the moments of `tiles` [(t, label)], each labelled with its time, on as many pages as they need; `crop`
    (x0, y0, x1, y1 in shares of the frame) zooms into a box; `cols` fixes the columns (2: before | after). Returns the
    pages: `out`, or out-1, out-2… when there are several."""
    from PIL import Image, ImageDraw
    if not tiles:
        return []
    W, H = frame_size(video)
    fps = video_fps(video)
    last = max(0, int(video_length(video) * fps + 0.5) - 1)
    box = ""
    if crop:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            die(f"crop {crop}: x0,y0,x1,y1 as shares of the frame, x0 < x1, y0 < y1")
        box = f"crop={round((x1 - x0) * W)}:{round((y1 - y0) * H)}:{round(x0 * W)}:{round(y0 * H)},"
        W, H = round((x1 - x0) * W), round((y1 - y0) * H)
    tw = width if crop else min(width, W)   # a crop is meant to be enlarged
    th = int(round(tw * H / W / 2)) * 2 + 22
    cols, rows = page_grid(tw, th, cols)
    fnt = font(fonts_of({}).get("bold"), 14)
    tmp = Path(tempfile.mkdtemp(prefix="ve-sheet-"))
    per_page, pages = cols * rows, []
    try:
        for start in range(0, len(tiles), per_page):
            batch = tiles[start:start + per_page]
            img = Image.new("RGB", (cols * tw, math.ceil(len(batch) / cols) * th), "white")
            d = ImageDraw.Draw(img)
            for i, (t, label) in enumerate(batch):
                n = min(last, max(0, int(t * fps + 1e-6)))     # the frame on screen at t
                f = tmp / f"{start}_{i}.png"
                run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, n / fps - 0.001):.4f}", "-i", video, "-frames:v", "1",
                     "-vf", f"{box}scale={tw}:{th - 22}:flags=lanczos", f])
                x, y = (i % cols) * tw, (i // cols) * th
                if f.exists():
                    img.paste(Image.open(f).convert("RGB"), (x, y + 22))
                d.text((x + 3, y + 3), f"{n / fps:.2f}s {label}"[:tw // 7], fill="black", font=fnt)
            name = out if len(tiles) <= per_page else out.with_name(f"{out.stem}-{len(pages) + 1}{out.suffix}")
            img.save(name, quality=90)
            pages.append(name)
        return pages
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ends_and_cuts(spec):
    """Frames every look at a reel starts with: the first, the last, both sides of each cut (as the render lays them)."""
    step = 1 / spec["fps"]
    tiles = [(0.0, "first frame")]
    for piece in laid_out(spec)[1:]:
        tiles += [(piece["cut"] - step, "last before cut"), (piece["cut"], "first after cut")]
    return tiles + [(spec["end"] - step, "last frame")]


def cmd_view(a):
    video = Path(a.video).expanduser().resolve()
    if not video.exists():
        die(f"no file {video}")
    length = video_length(video)
    tiles = ends_and_cuts(load_spec(a.spec)) if a.spec else [(0.0, "first frame"), (length - 0.001, "last frame")]
    t0, t1 = a.start if a.start is not None else 0.0, a.stop if a.stop is not None else length
    if a.start is not None or a.stop is not None:   # a window: only its frames
        tiles = [(t, lab) for t, lab in tiles if t0 <= t <= t1]
        if a.every:
            tiles += [(float(t), "") for t in np.arange(t0, t1 + 1e-6, a.every)]
    elif a.every:
        tiles += [(float(t), "") for t in np.arange(a.every, length, a.every)]
    tiles += [(t, "asked") for t in a.at or []]
    tiles.sort(key=lambda c: c[0])
    base = Path(a.out).expanduser().resolve() if a.out else Path.cwd() / f"{video.stem}.view.jpg"
    crop = [float(v) for v in a.crop.split(",")] if a.crop else None
    if crop and len(crop) != 4:
        die("--crop x0,y0,x1,y1 — four shares of the frame")
    pages = sheet(video, tiles, base, width=a.width, crop=crop)
    print(f"{len(tiles)} frames, up to {a.width} px wide, on {len(pages)} page(s):")
    for p in pages:
        print(f"  {p}")


# ---------------------------------------------------------------- cuts

def measure_cuts(video, planned=()):
    """The cuts of any finished file, by the style card's detector (style_card.cuts: ffmpeg scdet at its own threshold
    SCDET, a fade to black as one cut; a fade that closes the reel is no cut) → {count, times, shot lengths…}
    (style_card.shot_stats). The same numbers for our reel, a take and a competitor's hit. `planned` —
    [(second, window)] our own reel is cut at by its plan (planned_cuts): one the detector did not report, away from a
    found cut and from a fade's zone, is looked for within its window and counted if its scdet peak there is at least
    CONFIRM_SHARE of SCDET and under SCDET (over it the detector would have reported it) → `confirmed` [(t, score)]."""
    import style_card
    length = video_length(video)
    times, fades = style_card.cuts(video)
    closing = {b for a, b in fades if b > length - 1.0}
    times = [t for t in times if t not in closing]
    zones = [(a - 0.1, b + 0.4) for a, b in fades]   # where style_card drops a fade's own edges: the fade is its one cut
    low = style_card.SCDET * CONFIRM_SHARE

    def free(t, w, found):
        return all(abs(t - c) > w for c in found) and not any(z0 <= t <= z1 for z0, z1 in zones)
    confirmed = []
    missed = [(p, w) for p, w in planned if 0.05 < p < length - 0.05 and free(p, w, times)]
    scores = scene_scores(video) if missed else []
    for p, w in missed:
        near = [(sc, t) for t, sc in scores if abs(t - p) <= w and low <= sc < style_card.SCDET and
                free(t, w, times + [c for c, _ in confirmed])]
        if near:
            confirmed.append(max(near)[::-1])
    return {**style_card.shot_stats(sorted(times + [t for t, _ in confirmed]), length),
            **({"confirmed": [(round(t, 2), round(sc, 1)) for t, sc in confirmed]} if planned else {})}


def scene_scores(video):
    """[(t, score)] of every frame by ffmpeg scdet — the filter sets lavfi.scd.score on each frame and reports a cut only
    past its threshold."""
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", video, "-vf",
               "scdet,metadata=mode=print:key=lavfi.scd.score", "-an", "-f", "null", "-"]).stderr
    return [(float(t), float(s)) for t, s in re.findall(r"pts_time:([\d.]+)[^\n]*\n[^\n]*lavfi\.scd\.score=([\d.]+)", err)]


def planned_cuts(spec):
    """[(second, window)] the reel's plan cuts at: a join of pieces from different takes, or from seconds of one take
    JOIN_JUMP or more apart (a freeze of repeated frames is no cut), exact to the frame — JOIN_WINDOW; and the cuts
    inside the take its hand-off names (`cuts_in_take` through `keep`, written by intake into `_handoff.cuts`), read off
    the take's frames — CONFIRM_WINDOW."""
    pieces = laid_out(spec)
    joins = [b["cut"] for a, b in zip(pieces, pieces[1:])   # 2.67 − 2.17 is 0.4999…: half a second counts
             if a["take"] != b["take"] or abs(b["from"] - a["to"]) >= JOIN_JUMP - 1e-6]
    out = {round(t, 2): JOIN_WINDOW for t in joins}
    for t in (spec.get("_handoff") or {}).get("cuts") or []:
        out.setdefault(round(t, 2), CONFIRM_WINDOW)
    return sorted(out.items())


def video_fps(video):
    num, _, den = run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate", "-of",
                       "csv=p=0", video]).stdout.strip().strip(",").partition("/")
    return float(num) / float(den or 1)


def cut_sheet(video, times, out):
    """The frame before and the frame after every cut, side by side, a cut a row: the same people, clothes, place and
    layout on both sides is judged here by eye (an idea of remotion-shorts-skill's review sheet; sv.py's cut pairs for a
    take). Returns the pages."""
    half = 0.5 / video_fps(video)
    tiles = [x for i, t in enumerate(times, 1) for x in ((t - half, f"cut {i} before"), (t + half, f"cut {i} after"))]
    return sheet(video, tiles, out, cols=2)


def cmd_cuts(a):
    video = Path(a.video).expanduser().resolve()
    if not video.exists():
        die(f"no file {video}")
    c = measure_cuts(video)
    pages = cut_sheet(video, c["times"], Path(a.sheet).expanduser().resolve()) if a.sheet and c["times"] else []
    if a.json:
        print(json.dumps({**c, "shots": c["count"] + 1, "sheet": [str(p) for p in pages]}, ensure_ascii=False))
        return
    print(f"{video.name}: {c['count']} cut{'' if c['count'] == 1 else 's'}, {c['count'] + 1} shots" +
          (f" — at {', '.join(f'{t:.2f}' for t in c['times'])} s; shots {c['shot_min']}–{c['shot_max']} s, mean "
           f"{c['shot_mean']} s, {c['per_10s']} cuts per 10 s" if c["count"] else ""))
    for p in pages:
        print(f"  before | after: {p}")


# ---------------------------------------------------------------- check

class Report:
    """Rows of the check, printed as they come: a crash later must not swallow the rows above."""

    def __init__(self):
        self.rows, self.fail = [], 0

    def add(self, status, what, detail):
        self.rows.append((status, what, detail))
        self.fail += status == "FAIL"
        print(f"{status:4s}  {what}: {detail}", flush=True)


def lined_up(mix, ref):
    """The finished sound moved to sit on `ref` sample for sample: the codec and the limiters' look-ahead shift it by a few
    samples, and a waveform fit needs them gone."""
    from scipy.signal import fftconvolve
    n, L = len(mix), SR // 10
    lag = int(np.argmax(fftconvolve(mix, ref[:n][::-1], mode="full")[n - 1 - L:n + L])) - L
    return np.concatenate([mix[lag:], np.zeros(lag)]) if lag >= 0 else np.concatenate([np.zeros(-lag), mix[:lag]])


def voice_over_music(mix, sources, a, b):
    """dB of the takes' voice over the music in 1–4 kHz inside [a, b) of the finished mix: least-squares fit of the
    band-passed mix to the band-passed sources (the last one = the takes)."""
    sl = slice(int(a * SR), int(b * SR))
    A = np.stack([speech_band(x[sl]) for x in sources], 1)
    g, *_ = np.linalg.lstsq(A, speech_band(mix[sl]), rcond=None)
    return db(rms(g[-1] * A[:, -1])) - db(rms(A[:, :-1] @ g[:-1]))


def top_atoms(path, limit=64):
    """Names of the file's top-level MP4 boxes, in order."""
    names = []
    with open(path, "rb") as f:
        for _ in range(limit):
            head = f.read(8)
            if len(head) < 8:
                break
            size, kind = struct.unpack(">I4s", head)
            names.append(kind.decode("latin-1"))
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0] - 8
            elif size == 0:
                break
            f.seek(size - 8, 1)
    return names


def file_row(rep, video, spec, final):
    """What the platforms read off the file, in one row: codec, pixel format, sound, moov at the front, the picture and the
    sound as long as the spec; for the published file also its size. Limits: Instagram's Reels spec
    (developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media)."""
    end = spec["end"]
    o = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", video]).stdout)
    v = next(x for x in o["streams"] if x["codec_type"] == "video")
    a = next((x for x in o["streams"] if x["codec_type"] == "audio"), None)
    vlen, alen = float(v.get("duration", 0)), float((a or {}).get("duration", 0))
    wrong = []
    if abs(vlen - end) > 0.1 or abs(alen - end) > 0.1:
        wrong.append(f"picture {vlen:.2f} s and sound {alen:.2f} s, the spec ends at {end:.2f} s")
    if v.get("codec_name") not in ("h264", "hevc"):
        wrong.append(f"video {v.get('codec_name')}, needs H.264 or HEVC")
    if v.get("pix_fmt") != "yuv420p":
        wrong.append(f"{v.get('pix_fmt')}, needs yuv420p")
    if not a or a.get("codec_name") != "aac" or int(a.get("sample_rate", 0)) > 48000 or a.get("channels", 0) > 2:
        wrong.append("sound must be AAC, up to 48 kHz, mono or stereo: " +
                     (f"{a.get('codec_name')} {a.get('sample_rate')} Hz, {a.get('channels')} ch" if a else "none"))
    atoms = top_atoms(video)
    if "moov" not in atoms or "mdat" not in atoms or atoms.index("moov") > atoms.index("mdat"):
        wrong.append("moov is not at the front (no +faststart)")
    if final and (v.get("width"), v.get("height")) != FINAL_SIZE:
        wrong.append(f"{v.get('width')}×{v.get('height')}, the published file is {FINAL_SIZE[0]}×{FINAL_SIZE[1]} — ve finish")
    rep.add("FAIL" if wrong else "PASS", "file", "; ".join(wrong) or
            f"{v.get('codec_name')} {v.get('pix_fmt')} {v.get('width')}×{v.get('height')}, {a.get('codec_name')} "
            f"{a.get('sample_rate')} Hz {a.get('channels')} ch, moov first, {vlen:.2f} s of {end:.2f}")


def screen_sync(rep, spec):
    """The cartoon's picture on the TV and its sound in the mix are one clock: the steady sound's opening seconds are found
    in the cartoon file's own sound, and that cartoon second at video 0 must be screen.offset (a sound moved to clear a
    line while the offset stayed would play seconds off the picture)."""
    sc, what = spec["screen"], "the cartoon's sound on its picture"
    steady = steady_sounds(spec)
    if not steady or not has_audio(sc["cartoon"]):
        rep.add("FAIL", what, "not measured: no steady sound, or the cartoon file has no sound to match it against")
        return
    s = steady[0]
    x = pcm(s["file"], s.get("from", 0), 4.0)
    y = pcm(sc["cartoon"])
    if len(x) < SR or len(y) <= len(x) or rms(x) < 1e-4:
        rep.add("FAIL", what, "not measured: under 1 s of sound to match")
        return
    m = 1 << (len(y) + len(x)).bit_length()
    c = np.fft.irfft(np.fft.rfft(y, m) * np.conj(np.fft.rfft(x, m)), m)[:len(y) - len(x) + 1]
    energy = np.sqrt(np.convolve(y ** 2, np.ones(len(x)), "valid")) * np.linalg.norm(x) + 1e-9
    at0 = int(np.argmax(c / energy[:len(c)])) / SR - s["at"]          # the cartoon second heard at video 0
    off = float(sc.get("offset", 0))
    rep.add("PASS" if abs(at0 - off) <= 0.04 else "FAIL", what,
            f"the sound plays cartoon second {at0:.2f} at video 0, the picture {off:.2f} (screen.offset)" +
            ("" if abs(at0 - off) <= 0.04 else " — make them one number"))


def steady_checks(rep, spec, mix):
    """A steady sound measured in the finished file: the file fitted to that sound and the takes' own sound, 0.5 s at a
    time, gives the gain the steady sound plays at (the takes' voices are taken up by the second term, not by it). Then
    the lines and the takes' other sound are compared with it (the boy 11 dB over the TV, his climb over it, the TV dipping
    under him)."""
    n = len(mix)
    for snd in steady_sounds(spec):
        x = sound_on_timeline(snd, n)
        name = Path(snd["file"]).name
        stop = steady_stop(spec, snd)
        if stop < steady_until(spec) - 0.05:
            rep.add("FAIL", f"steady «{name}» plays to the end", f"stops at {stop:.2f} s, the video runs to "
                    f"{steady_until(spec):.2f} s before its fade: the TV goes silent")
        y = lined_up(mix, x)
        # the takes' own sound as a second regressor: a loud take over a quiet stretch of the screen leaked into the
        # screen's estimate and showed false dips and jumps of 2–3 dB, both ways. With it the estimate is the screen's
        # alone; the takes' processing (line gains, take_quiet, highpass) is mostly a gain per window, which the second
        # coefficient takes up. Not modelled — they can still read as a false dip of 1–2 dB: take_denoise, the takes' own
        # limiter, a raised take_gain_db, the fades at cuts, ffmpeg's highpass shape
        z = take_audio_on_timeline(spec, n) if spec["picture"] and spec["take_gain_db"] > -60 else np.zeros(n)
        if spec["take_highpass_hz"]:
            z = highpass(z, spec["take_highpass_hz"])
        W, rows, comp = SR // 2, [], np.zeros(n)
        fade_from = steady_until(spec)
        for i in range(0, n - W + 1, W):
            xa, ya, za = x[i:i + W], y[i:i + W], z[i:i + W]
            if rms(xa) < 1e-3:
                continue
            # two terms only where the take is not the screen's own sound: a take that carries the same cartoon (a cut to it
            # full-screen) would take up a doubled screen in its coefficient and pass it
            alike = abs(np.dot(xa, za)) / (np.linalg.norm(xa) * np.linalg.norm(za) + 1e-12) if rms(za) > 1e-6 else 1.0
            if alike < 0.1:   # chance likeness of a loud laugh and the screen stayed ≤ 0.03; 0.3 hid a partial copy
                g = float(np.linalg.lstsq(np.stack([xa, za], 1), ya, rcond=None)[0][0])
            else:
                g = float(np.dot(xa, ya) / np.dot(xa, xa))
            comp[i:i + W] = g * xa                         # taken out of the rest everywhere, the closing fade too
            if (i + W) / SR <= fade_from:                  # but the fade is meant: not a dip
                rows.append((i / SR, max(db(max(g, 1e-9)), -60.0)))   # gone ⇒ −60, not −180
        if len(rows) < 2:
            rep.add("FAIL", f"steady «{name}» holds one level", "not measured: the sound is too quiet or too short")
            continue
        med = float(np.median([g for _, g in rows]))
        off = [(t, g - med) for t, g in rows if abs(g - med) > STEADY_TOL]
        rep.add("FAIL" if off else "PASS", f"steady «{name}» holds one level",
                (f"{len(off)} of {len(rows)} windows off, {min(d for _, d in off):+.1f}…{max(d for _, d in off):+.1f} dB; "
                 + ", ".join(f"{t:.1f} s {d:+.1f}" for t, d in off[:4]) + " — it dips or jumps: a compressor, limiter or "
                 "normaliser on the mix, a duck or a cut on it") if off else
                f"every 0.5 s within ±{STEADY_TOL:g} dB of its gain (worst {max(abs(g - med) for _, g in rows):.1f})")
        rest = y - comp
        scr = loud_half(comp)
        if spec["songs"] or [s for s in spec["sounds"] if not s.get("steady")]:
            # the rest would hold the song or the other sounds too, not just the take
            for what in [f"«{ln['text'][:30]}» level with «{name}»" for ln in spec["lines"]] + [
                    f"the takes' moves under «{name}»"]:
                rep.add("SKIP", what, "a song or another sound is in the mix: the rest is not the take alone")
            continue
        lo, hi = STEADY_LINE
        for ln in spec["lines"]:
            v = loud_half(rest[int(ln["t"] * SR):int(ln["end"] * SR)]) - scr
            rep.add("FAIL" if v > hi else ("WARN" if v < lo else "PASS"), f"«{ln['text'][:30]}» level with «{name}»",
                    f"{v:+.1f} dB against its speech (allowed {lo:+g}..{hi:+g}; above — the voice shouts over the screen)")
        free = np.ones(len(rest), bool)
        for ln in spec["lines"]:   # the lines' own spans: a thump or a gasp right after a line counts as a move
            free[max(0, int(ln["t"] * SR)):int(ln["end"] * SR)] = False
        W2, hop = int(STEADY_MOVE_WIN * SR), SR // 20
        wins = [(i / SR, loud_half(rest[i:i + W2]) - scr) for i in range(0, len(rest) - W2 + 1, hop)
                if free[i:i + W2].all() and (i + W2) / SR <= fade_from]     # in the fade the projection leaves a residue
        if not wins:
            rep.add("SKIP", f"the takes' moves under «{name}»", "no 0.25 s of the take outside the lines to measure")
        else:
            t, v = max(wins, key=lambda w: w[1])
            lo, hi = STEADY_MOVES
            rep.add("FAIL" if v > hi else ("WARN" if v > lo else "PASS"), f"the takes' moves under «{name}»",
                    f"loudest {STEADY_MOVE_WIN:g} s outside lines {v:+.1f} dB at {t:.2f} s against its speech (WARN over {lo:+g}, "
                    f"FAIL over {hi:+g}: rustle and steps over the screen — take_quiet there)")


WORDS_OWED = ("a song playing there has no words file, or an empty one — creative-director owes it (handoff-cd.json, "
              "song.words): without the sung words this is not measured")


def over_song(sung, shift=None):
    """One criterion for the line against the song, in intake and check alike: the words sung under its seconds. The FAIL
    names both ways out — a pause cut that did not need re-cutting stuck a test reel — and,
    when a pause of the song is wide enough, the shift of the song's cut that brings it under the line (pause_shift)."""
    hint = "" if shift is None else (
        f"; the nearest pause wide enough, {shift[2]:.2f}–{shift[3]:.2f} s of the reel, comes under the line with the "
        f"song's cut window moved by {shift[0]:+.2f} s (any of {shift[0]:+.2f}…{shift[1]:+.2f}): cut_song.py with "
        "every from-to moved so — it refuses a cut through a word or off the beat")
    return ("sung under it: " + " ".join(sung[:6]) + " — if the line's seconds are wrong: seedance-video `sv handoff … "
            "--line-at T0-T1`; if the voice really is over sung words: creative-director step 5 (a shorter line or a re-cut "
            "of the pause), then `ve intake`" + hint)


def line_shift(spec, ln):
    """pause_shift for the hero's line; None for the opening, whose fix is the song's `enters_at`, not its cut."""
    op = opening_line(spec)
    return None if op is not None and op.get("text") == ln.get("text") else pause_shift(spec, ln["t"], ln["end"])


def pause_shift(spec, t0, t1):
    """The smallest move of the song's cut window that puts a pause between its words under the line at t0–t1 of the
    reel → (move, other end of the moves that work, pause start, pause end in the reel now), or None. Both models said
    the line 0.35–1.2 s off its planned second (in our test reels; −0.5…+1.15 s in another batch): moving the window
    by +d plays every word d earlier, so the pause [g0, g1] covers the line for d in [g0 − t0, g1 − t1]."""
    best = None
    for s, a, b in song_spans(spec)[:1]:                 # the song the opening hands over to
        words = sorted((a + w0 - s["song_at"], a + w1 - s["song_at"]) for w0, w1, _ in song_words(s))
        for (_, g0), (g1, _) in zip(words, words[1:]):
            # the move printed in hundredths, rounded away from zero: +0.334 printed +0.33 leaves the word under the line
            lo, hi = math.ceil((g0 - t0) * 100 - 1e-6) / 100, math.floor((g1 - t1) * 100 + 1e-6) / 100
            if lo <= hi and not lo <= 0 <= hi:
                d, other = (lo, hi) if lo > 0 else (hi, lo)
                if best is None or abs(d) < abs(best[0]):
                    best = (d, other, g0, g1)
    return best


def cmd_check(a):
    spec = load_spec(a.spec)
    video = Path(a.video).expanduser().resolve() if a.video else Path(spec["out"])
    if not video.exists():
        die(f"no finished file {video}: render first or pass --video")
    rep, end, fps = Report(), spec["end"], spec["fps"]
    print(f"Checking the finished file {video.name} against {Path(a.spec).name}\n")
    handoff_row(rep, spec)
    if spec["_level_owner"] or any(s.get("level") for s in spec["songs"]):
        rep.add("FAIL" if spec["_level_owner"] else "PASS", "the song's level comes from the hand-off",
                "; ".join(spec["_level_owner"]) or "song.level of handoff-cd.json")
        if level_unused(spec):
            rep.add("WARN", "song.level before the song comes in", level_unused(spec))
    if scenario_lines(spec):
        rep.add("FAIL" if spec["_line_owner"] else "PASS", "the line's seconds come from the hand-off",
                "; ".join(spec["_line_owner"]) or "opening_in_take / line_in_take of handoff-sv.json through its keep")

    # the file and its sound
    file_row(rep, video, spec, a.final)
    rates = {take_fps(t, own=True) for t in {p["take"] for p in spec["picture"]}}
    if len(rates) == 1 and None not in rates:   # the render resamples the take to the spec's rate: 24 under a 25-fps take
        # dropped a frame a second. A take of another rate (29.97 …) or takes of several rates: no row, the editor's call
        rate = rates.pop()
        rep.add("PASS" if spec["fps"] == rate else "FAIL", "the spec's fps is the take's",
                f"{spec['fps']:g} fps" + ("" if spec["fps"] == rate else f", the take plays at {rate} — a frame dropped or "
                                         f"doubled every so often: set `fps` to {rate} in the spec (intake drafts the take's "
                                         "own; a kept spec keeps the old number)"))
    st = run(["ffmpeg", "-hide_banner", "-nostats", "-i", video, "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr
    m_i, m_p = re.findall(r"I:\s+(-?[\d.]+) LUFS", st), re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", st)
    if m_i and m_p:
        li, pk = float(m_i[-1]), float(m_p[-1]) if m_p[-1] != "-inf" else -99.0
        rep.add("PASS" if abs(li - LOUDNESS) <= LUFS_TOL and pk <= PEAK_MAX else "FAIL", "loudness",
                f"{li:.1f} LUFS (target {LOUDNESS:g} ± {LUFS_TOL:g}), true peak {pk:.1f} dBTP (max {PEAK_MAX:g})")
    else:
        rep.add("FAIL", "loudness", "not measured: ffmpeg ebur128 printed no loudness for this file")
    mix = pcm(video)
    n = len(mix)
    half = [db(rms(mix[i:i + SR // 2])) for i in range(0, n - SR // 4, SR // 2)]
    spoken = [(ln["t"], ln["end"]) for ln in spec["lines"]   # a pause between the words of a line that is heard is no hole
              if loud_half(mix[int(ln["t"] * SR):int(ln["end"] * SR)]) > START_DB]
    holes = [i * 0.5 for i, v in enumerate(half) if v < HOLE_DB and not any(a <= i * 0.5 + 0.25 < b for a, b in spoken)]
    rep.add("PASS" if half and not holes else "FAIL", "sound from the first frame, no silence",
            "the file has no sound" if not half else
            (f"silent half-seconds at {', '.join(f'{t:.1f}' for t in holes)} s (under {HOLE_DB:g} dB, outside the spoken "
             "lines)" if holes else f"0–0.5 s at {half[0]:.0f} dB, quietest half-second outside the lines "
             f"{min([v for i, v in enumerate(half) if not any(a <= i * 0.5 + 0.25 < b for a, b in spoken)] or half):.0f} dB"))

    # the opening, the song and the spoken lines
    takes = take_audio_on_timeline(spec, n) if spec["picture"] else np.zeros(n)
    srcs = songs_on_timeline(spec, n)
    opening = opening_line(spec)
    want = spec.get("_handoff") or {}
    if opening is not None:   # intake wants an opening of every scenario; a one-off edit has none, and no row
        a0, b0 = opening["t"], min(opening["end"], FIRST_SECONDS)
        voice = loud_half(mix[int(a0 * SR):int(b0 * SR)]) if b0 > a0 else -180.0
        ok = a0 < FIRST_SECONDS and voice > START_DB
        rep.add("PASS" if ok else "FAIL", f"a voice in the first {FIRST_SECONDS:g} s",
                f"«{opening['text'][:30]}» from {a0:.2f} s, its loudest half {voice:.0f} dB (needs over {START_DB:g})" +
                ("" if ok else " — the opening's voice is late or not heard: seedance-video `sv handoff` (opening_in_take), "
                 "or the take is re-shot with the person speaking from its first second"))
    if srcs:
        mix = lined_up(mix, sum(srcs) + takes * 10 ** (spec["take_gain_db"] / 20))
        first = spec["songs"][0]["at"]
        lead = db(rms(songs_on_timeline(spec, n, heard=False)[0][int(first * SR):int((first + 0.5) * SR)]))   # as cut:
        # its own sound; a knob low there is judged by song_entry_quiet
        due = want.get("enters_at")
        off = song_entry_problem(spec)   # the same words intake prints on the same files
        quiet = song_entry_quiet(spec)
        rep.add("PASS" if not off and not quiet and lead > START_DB else "FAIL", "the song comes in on time and on sound",
                f"first song at {first:.2f} s" + (f" (the hand-off: enters_at {due:.2f} s)" if due is not None else "") +
                (f", the opening's voice ends at {opening['end']:.2f} s" if opening is not None else "") +
                f", its own first 0.5 s there at {lead:.0f} dB" + (f" — {off}" if off else "") + (f" — {quiet}" if quiet else "") +
                ("" if lead > START_DB else f" — it comes in on silence (needs over {START_DB:g} dB): the cut song opens "
                 "quiet, back to creative-director"))
    for key in ("opening", "line"):   # a line the scenario has cannot leave the spec while its voice stays in the take
        if want.get(key):
            got = any(set(norm_words(want[key])) <= set(norm_words(ln["text"])) for ln in spec["lines"])
            rep.add("PASS" if got else "FAIL", f"the scenario's {key} is in the spec",
                    f"«{want[key]}»" + ("" if got else " — not in lines: the voice is still in the take; put it back"))
    handed = handoff_captions(spec) if scenario_lines(spec) else None
    for ln, key, _ in scenario_lines(spec):   # every spoken line is subtitled, the opening too
        miss = subtitle_problem(ln, key, spec["captions"])
        if miss:   # who broke it: the spec's captions, drawn from the hand-off, or the hand-off itself
            miss = miss[1] + (f" — {SUBTITLE_FIX[miss[0]]}, or the spec's captions differ: the hand-off is not readable"
                              if handed is None else " — the hand-off has it, the spec lost it: copy it back from "
                              "handoff-cd.json" if not subtitle_problem(ln, key, handed) else f" — {SUBTITLE_FIX[miss[0]]}")
        rep.add("FAIL" if miss else "PASS", f"line «{ln['text'][:30]}» has its subtitle", miss or
                "captions over its seconds carry its words")
    for ln in spec["lines"] if srcs else []:
        sung = sung_under(spec, ln["t"], ln["end"])
        rep.add("FAIL" if sung is None or sung else "PASS", f"line «{ln['text'][:30]}» in the song's pause",
                WORDS_OWED if sung is None else over_song(sung, line_shift(spec, ln)) if sung else
                "no sung word under it")
    for ln, lv in zip(spec["lines"], line_levels(spec) if srcs else []):
        what = f"line «{ln['text'][:30]}» audible"
        if lv.get("alone"):   # before the song: nothing to stand over; its voice is measured by «a voice in the first …»
            rep.add("PASS", what, f"no music under it (line gain {lv['gain_db']:+.1f} dB)")
            continue
        if lv["over_db"] is None:
            rep.add("FAIL", what, f"no voice in the takes' sound at {ln['t']:.2f}–{ln['end']:.2f} s: the takes are muted, "
                    "or the line's seconds are wrong — seedance-video `sv handoff … --line-at T0-T1`")
            continue
        ratio = voice_over_music(mix, srcs + [takes], ln["t"], ln["end"])
        rep.add("PASS" if ratio >= VOICE_MIN else "WARN" if ratio >= 0 else "FAIL", what,
                f"voice {ratio:+.1f} dB over the music in 1–4 kHz, {VOICE_MIN:+g} is heard with ease (line gain "
                f"{lv['gain_db']:+.1f} dB)" + ("" if ratio >= VOICE_MIN else f" — {QUIET_LINE if ratio >= 0 else LOST_LINE}"))
    if srcs:   # the song plays to the reel's end (a project rule); a little short — the reel ends with it
        how, left = song_end(spec), song_stop(spec)
        rep.add("PASS" if not how else "WARN" if how[0] == "trim" else "FAIL", "the song plays to the end",
                f"the song plays to {end:.2f} s" if not how else
                f"the song stops at {left[0]:.2f} s, {left[1]:.2f} s before the end, and breaks off there: set `end` to "
                f"{how[1]:g} (intake drafts it so)" if how[0] == "trim" else how[1])
    if srcs:   # a word sung inside the closing fade (without a fade: in the last frame) is cut
        fade = min(end - spec["fade_out"], end - 1 / fps)
        cut = sung_under(spec, fade, end)
        rep.add("FAIL" if cut is None or cut else "PASS", "the end does not cut a sung word",
                WORDS_OWED if cut is None else (f"sung inside the closing fade {fade:.2f}–{end:.2f} s: {' '.join(cut[:6])} — "
                                                "end on the breath before it") if cut else "ends in a breath of the song")

    # captions: drawn from the spec at the file's size and measured on those pixels, against the faces of the clean picture
    rows = caption_rows(spec, *frame_size(video))
    for c, ok, note, _ in rows:
        rep.add("PASS" if ok else "FAIL", f"caption «{c['text'][:30]}»", note)
    bad = caption_timing(spec["captions"], end)
    call = end_call_missing(spec)
    if ((spec.get("_handoff") or {}).get("post") or {}).get("send_call"):
        rep.add("FAIL" if call else "PASS", "the end card names whom to send it to",
                call or f"«{spec['_handoff']['post']['send_call']}» on the plate at the end")
    elif (spec.get("_handoff") or {}).get("hook_code"):   # a reel of the new hand-off: no phrase is right for a loss only
        rep.add("WARN", "the end card names whom to send it to", "the post brief has no send_call — right for a reel about "
                "a loss only; otherwise creative-director forgot the ending «Send this to …»")
    rep.add("FAIL" if bad else "PASS", "a caption on screen all the time", "; ".join(bad) or
            f"back to back from 0 s to the end, at most {MAX_LAYERS} at once, none over {CAPTION_CPS} chars/s, "
            f"each read caption held as long as reading it aloud + {READ_SPARE:g} s")

    # the cuts of the finished file against the scenario's shots (a project decision: several shots a reel)
    due = planned_cuts(spec)
    cuts = measure_cuts(video, due)
    plan = (spec.get("_handoff") or {}).get("shots")
    said = f"{cuts['count']} cuts, {cuts['count'] + 1} shots" + (
        f" at {', '.join(f'{t:.2f}' for t in cuts['times'])} s" if cuts["count"] else "") + (
        f" ({', '.join(f'{t:.2f} s confirmed, its peak {s:g}' for t, s in cuts['confirmed'])}: planned, under the "
        f"detector's threshold, over {CONFIRM_SHARE:g} of it near the plan's second)" if cuts.get("confirmed") else "") + (
        f"; the take's hand-off and the pieces cut at {', '.join(f'{t:.2f}' for t, _ in due)} s" if due else "")
    if plan:
        rep.add("PASS" if cuts["count"] + 1 == plan else "WARN", "shots as the scenario plans", said +
                f"; the scenario plans {plan}" + ("" if cuts["count"] + 1 == plan else
                " — a flash the detector took for a cut, a soft cut nobody planned, or a planned cut with no peak even at "
                "half the threshold: see the before | after sheet; a shot really missing is seedance-video's (the judge "
                "counts the shots)"))
    else:
        rep.add("PASS", "shots as the scenario plans", said + "; no scenario plan to compare (a one-off edit)")
    if cuts["times"]:
        pages = cut_sheet(video, cuts["times"], video.with_suffix(".cuts.jpg"))
        print(f"      before | after every cut — the same people, clothes and place on both sides: "
              f"{', '.join(map(str, pages))}")

    # rare tasks: the TV of a room take, the style card of a sample reel
    if steady_sounds(spec):
        steady_checks(rep, spec, mix)
    if spec.get("screen"):
        screen_sync(rep, spec)
    if a.style:
        import style_card
        card = json.loads(Path(a.style).expanduser().read_text())
        print(f"\nStyle against the card «{card['name']}» (style_card.py):")
        for status, what, detail in style_card.against(video, card, a.payoff)[0]:
            rep.add(status, f"style: {what}", detail)

    if a.sheet:   # the one sheet to look at before READY
        tiles = ends_and_cuts(spec) + [(float(t), "") for t in range(1, int(end))]
        tiles += [(t, "caption on a face") for *_, on in rows for t in on]
        pages = sheet(video, sorted(tiles, key=lambda x: x[0]), video.with_suffix(".ve-sheet.jpg"))
        print(f"\nFrames to look at — a frame a second, the ends, both sides of every cut, every caption on a face: "
              f"{', '.join(map(str, pages))}")
    skip = sum(r[0] == "SKIP" for r in rep.rows)
    print(f"\n{rep.fail} FAIL, {sum(r[0] == 'WARN' for r in rep.rows)} WARN" + (f", {skip} SKIP (not measured)" if skip else ""))
    print("READY" if not rep.fail else f"NOT READY — {rep.fail} FAIL")
    sys.exit(1 if rep.fail else 0)


# ---------------------------------------------------------------- style card (rare task)

def cmd_style(a):
    import style_card
    if a.card:
        sys.exit(style_card.cmd_compare(a.video, a.card, a.payoff, a.save))
    if not a.out:
        die("style: --out card.json for a sample, or --card card.json to measure a file against one")
    card = style_card.measure(Path(a.video).expanduser(), a.name, a.source, a.ignore)
    Path(a.out).write_text(json.dumps(card, ensure_ascii=False, indent=1))
    style_card.print_card(card)
    print(f"\ncard → {a.out}  (payoff: write {{t, what}} by hand from the frames)")


# ---------------------------------------------------------------- finish, intake, final

SF_PY = str(Path(__file__).resolve().with_name("screen_fit.py"))


def step(cmd, what):
    """One outside step of the staged finish; its output goes to the screen, a failed step stops with its words."""
    print(f"\n== {what}", flush=True)
    r = run(cmd)
    print(r.stdout + r.stderr, end="", flush=True)
    if r.returncode:
        die(f"finish stopped: {what} failed")


def screen_finish(spec, out):
    """The staged finish of a screen reel: the clean picture at the draft's size (screen_fit.py finds the screen on it)
    and at 1080, both from the takes → the cartoon on the TV → captions at 1080. The stages stay in finish/ beside the
    spec, not beside the reel."""
    work = Path(spec["_dir"]) / "finish"
    work.mkdir(exist_ok=True)
    clean, big, tv, sc = work / "clean.mp4", work / "1080.mp4", work / "tv.mp4", spec["screen"]
    render(spec, clean, notext=True)
    render(spec, big, notext=True, final=True)
    x264 = ["-c:v", "libx264", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "yuv420p", "-c:a", "copy"]
    try:   # screen_fit.py needs OpenCV: this interpreter when it has it, else uv brings it (free, local)
        import cv2  # noqa: F401
        fit = [sys.executable, SF_PY]
    except ImportError:
        fit = ["uv", "run", "--no-project", "--python", "3.12", "--with", "numpy", "--with", "opencv-python-headless",
               "python", SF_PY]
    fit += [clean, sc["cartoon"], tv, "--offset", -float(sc.get("offset", 0)), "--base", big]
    fit += (["--stabilize"] if sc.get("stabilize") else []) + (["--stroke", sc["stroke"]] if sc.get("stroke") else [])
    fit += ["--ignore", ",".join(str(v) for v in sc["ignore"])] if sc.get("ignore") else []
    step(fit, "the cartoon on the TV (screen_fit.py) — references/screen-insert.md")
    if sc.get("stabilize"):   # the alignment re-samples the frames after the finish and softens them
        step(["ffmpeg", "-v", "error", "-y", "-i", tv, "-vf", "unsharp=5:5:0.45:5:5:0.0", "-crf", "16"] + x264 +
             [work / "tv-sharp.mp4"], "last unsharp")
        tv = work / "tv-sharp.mp4"
    render(spec, out, base=tv)


def cmd_finish(a):
    """The published file: one encode from the takes to FINAL_SIZE with the captions drawn at that size (a screen reel: the
    staged finish), then `check --final` on it, kept beside the file as <out>.check.txt — nothing else lands there."""
    spec = load_spec(a.spec)
    out = Path(a.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if spec.get("screen"):
        screen_finish(spec, out)
    else:
        render(spec, out, final=True)
    said, code = io.StringIO(), 1
    try:
        with contextlib.redirect_stdout(said):
            main(["check", a.spec, "--video", str(out), "--final"])
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        said.write("" if isinstance(e.code, int) or not e.code else f"{e.code}\n")
    print(said.getvalue(), end="")
    out.with_suffix(".check.txt").write_text(said.getvalue())
    sys.exit(code)


HANDOFF = {   # every field of the two hand-off files (references/handoff.md); spend_usd holds any keys
    "creative-director": {"": {"scenario", "hook_code", "opening", "shots", "song", "take_seconds", "line", "captions", "post",
                               "spend_usd", "dry_run", "not_run"},
                          "opening": {"who", "text", "end"},
                          "shots[]": {"t", "end", "size", "angle", "move", "event"},
                          "song": {"file", "words", "song_at", "enters_at", "cue", "bpm", "level"}, "line": {"who", "text", "gap"},
                          "captions[]": {"t", "end", "text", "kind", "where", "y", "size", "x"},
                          "post": {"brief", "send_call"}},
    "seedance-video": {"": {"take", "verdict", "keep", "gates", "prompt", "opening_in_take", "line_in_take", "cuts_in_take",
                            "cartoon", "spend_usd"},
                       "opening_in_take": {"t", "end", "how"}, "line_in_take": {"t", "end", "how"}},
}
LINE_HOW = ("measured", "manual")   # how sv handoff found the line in the take: under the judge's lips, or by hand
SEND_CALL_START = "Send this to"   # the ending of every reel but a loss (a project decision)
OPENING_END_MAX = 3.5    # s: the opening line ends by then (the hand-off contract)
ENTERS_TOL = 0.05        # s: song.enters_at = opening.end, rounding on both sides


def unknown_fields(d, who):
    """Fields of a hand-off file this script does not know, named: a field dropped in silence is a decision lost."""
    out = []
    for group, known in HANDOFF[who].items():
        inner = d.get(group.rstrip("[]")) if group else d
        for item in inner if isinstance(inner, list) else [inner]:
            for k in item if isinstance(item, dict) else []:
                if k not in known and not k.startswith("_"):
                    out.append(f"{who}: unknown field {group + '.' if group else ''}{k} — video-edit does not read it; "
                               f"known here: {', '.join(sorted(known))}")
    return sorted(set(out))


def handoff_problems(cd, sv, reel):
    """What is missing in the two hand-off files, in words; [] = complete."""
    bad = []

    def need(d, key, who, kind=None):
        if key not in d or d[key] in (None, "", []):
            bad.append(f"{who}: no `{key}`")
            return False
        if kind and not isinstance(d[key], kind):
            bad.append(f"{who}: `{key}` is not {getattr(kind, '__name__', 'a number')}")
            return False
        return True

    def file_ok(path, who):
        if not (reel / path).expanduser().exists():
            bad.append(f"{who}: no file {path}")
    if need(cd, "scenario", "creative-director"):
        file_ok(cd["scenario"], "creative-director")
    need(cd, "hook_code", "creative-director", str)
    need(cd, "shots", "creative-director", list)
    opening_end = None
    # a reel opens with a spoken line or, `opening: null`, with the song (the project's profile names the start); the room
    # take under a cartoon on its TV (seedance-video cartoon.md, part 3) has neither — its sound is the cartoon's
    song_first = "opening" in cd and cd["opening"] is None and not sv.get("cartoon")
    if not song_first and (cd.get("opening") or not sv.get("cartoon")) and need(cd, "opening", "creative-director", dict) and \
            need(cd["opening"], "text", "creative-director opening") and \
            need(cd["opening"], "end", "creative-director opening", (int, float)):
        opening_end = cd["opening"]["end"]
        if opening_end > OPENING_END_MAX:
            bad.append(f"creative-director opening: ends at {opening_end} s — the opening line ends by {OPENING_END_MAX:g} s")
    if (cd.get("song") or not sv.get("cartoon")) and need(cd, "song", "creative-director", dict):   # a TV reel may run
        # on the cartoon alone
        for k in ("file", "words"):
            need(cd["song"], k, "creative-director song")
        if cd["song"].get("song_at", 0) != 0:
            bad.append(f"creative-director song: song_at {cd['song']['song_at']} — the cut song plays from its own 0; where "
                       "it comes in is `enters_at`")
        if "level" in cd["song"] and level_problem(cd["song"]["level"]):
            bad.append(f"creative-director song: {level_problem(cd['song']['level'])}")
        if need(cd["song"], "enters_at", "creative-director song", (int, float)):
            at, cue = cd["song"]["enters_at"], cd["song"].get("cue")
            if opening_end is not None and abs(at - opening_end) > ENTERS_TOL:
                bad.append(f"creative-director song: enters_at {at} s, the opening ends at {opening_end} s — the song "
                           "comes in right after the opening line, one number for both")
            if song_first and at > OPENING_GAP_MAX:
                bad.append(f"creative-director song: enters_at {at} s and `opening` is null — a reel without an opening "
                           f"line opens with the song, by {OPENING_GAP_MAX:g} s; a line before the song is `opening`")
            if cue is not None and not (isinstance(cue, (int, float)) and not isinstance(cue, bool) and cue >= 0 and
                                        CUE_DELAY[0] - ENTERS_TOL <= at - cue <= CUE_DELAY[1] + ENTERS_TOL):
                bad.append(f"creative-director song: cue {cue!r} s, enters_at {at} s — the song comes in "
                           f"{CUE_DELAY[0]:g}–{CUE_DELAY[1]:g} s after the touch that starts it")
        for k in ("file", "words"):
            if cd["song"].get(k):
                file_ok(cd["song"][k], "creative-director song")
    need(cd, "captions", "creative-director", list)
    if need(cd, "post", "creative-director", dict) and cd["post"].get("send_call") is not None and \
            not str(cd["post"]["send_call"]).startswith(SEND_CALL_START):   # the ending is «Send this to …»
        bad.append(f"creative-director post: send_call {cd['post']['send_call']!r} — the whole ending phrase, "
                   f"«{SEND_CALL_START} …», or null in a reel about a loss")
    if not all(isinstance(x, dict) and isinstance(x.get("t"), (int, float)) and isinstance(x.get("end"), (int, float))
               for x in cd.get("shots") or []):
        bad.append("creative-director: `shots` — one entry per shot, each with its `t` and `end` seconds")
    need(cd, "spend_usd", "creative-director", dict)
    cuts = sv.get("cuts_in_take")
    if cuts is not None and not (isinstance(cuts, list) and all(isinstance(t, (int, float)) for t in cuts)):
        bad.append(f"seedance-video: `cuts_in_take` {cuts!r} — a list of the take's seconds")
    if need(sv, "take", "seedance-video"):
        file_ok(sv["take"], "seedance-video")
    if sv.get("verdict") not in ("keep", "post"):
        bad.append(f"seedance-video: verdict {sv.get('verdict')!r} — only a take judged keep or post is assembled")
    need(sv, "keep", "seedance-video", list)
    if need(sv, "gates", "seedance-video"):
        file_ok(sv["gates"], "seedance-video")
    need(sv, "spend_usd", "seedance-video")
    if cd.get("line") is not None and need(cd, "line", "creative-director", dict):   # a reel without a line: none or null
        need(cd["line"], "text", "creative-director line")
    for key, sv_key in SCENARIO_LINES:   # the opening and the hero's line: each found in the take, or neither has it
        lt = sv.get(sv_key)
        if lt is not None and (not isinstance(lt, dict) or lt.get("how") not in LINE_HOW):
            bad.append(f"seedance-video: `{sv_key}` {lt} has no `how` ({' or '.join(LINE_HOW)}) — it was handed off before "
                       "the line was measured in the take: run `sv handoff` again")
        if cd.get(key) and not lt:
            bad.append(f"seedance-video: the scenario has {'an opening' if key == 'opening' else 'a line'}, the take "
                       f"hand-off has no `{sv_key}`")
        if lt and not cd.get(key):
            bad.append(f"creative-director: the take carries `{sv_key}`, the scenario has no `{key}`")
    if cd.get("song", {}).get("words") and (reel / cd["song"]["words"]).expanduser().exists():
        if not song_words({"words": str((reel / cd["song"]["words"]).expanduser())}):
            bad.append(f"creative-director song: {cd['song']['words']} holds no words this script can read")
    if sv.get("cartoon"):
        file_ok(sv["cartoon"], "seedance-video")
    return bad


CAPTION_KINDS = {"hook": "plate", "thought": "thought", "lyric": "karaoke", "line": "line", "question": "question"}


def caption_from_handoff(c):
    """A caption of handoff-cd.json (kinds by meaning) → a caption of the spec (kinds by look). A thought is written there
    as «*words* emoji»; the spec draws «words|emoji». `where` is not carried: editing places the caption itself."""
    kind, text = c.get("kind"), c.get("text", "")
    if kind not in CAPTION_KINDS and kind not in CAPTION:
        die(f"creative-director caption «{text[:30]}»: kind {kind!r} — the hand-off knows {', '.join(CAPTION_KINDS)} "
            "(no site: the address lives only in the post)")
    if kind == "thought" and "|" not in text:
        m = re.match(r"^\s*\*?(.*?)\*?\s*([^\w\s.,!?…'\"*-]+)?\s*$", text)
        words, emoji = (m.group(1), m.group(2)) if m else (text, None)
        text = f"{words.strip()}|{emoji}" if emoji else words.strip()
    return {"t": c["t"], "end": c["end"], "text": text, "kind": CAPTION_KINDS.get(kind, kind),
            **{k: c[k] for k in ("y", "size", "x") if k in c}}


def opening_late(spec):
    """The opening's voice in the reel starts after the first FIRST_SECONDS (a person speaks in them) → words, or None."""
    ln = opening_line(spec)
    if ln is not None and ln.get("t", 0) >= FIRST_SECONDS:
        return (f"the opening «{ln['text'][:30]}» starts at {ln['t']:.2f} s of the reel — a person speaks in the first "
                f"{FIRST_SECONDS:g} s: seedance-video `sv handoff` (opening_in_take) if its seconds are wrong, else the "
                "take's first seconds are kept (handoff-sv.json `keep`)")
    return None


def takes_as_rendered(spec):
    """The takes' sound alone, as the render lays it — the highpass, take_gain_db, the lines' gains, take_quiet,
    take_denoise and the closing fade — on the analysis timeline: the same audio_graph without songs and sounds."""
    tmp = Path(tempfile.mkdtemp(prefix="ve-takes-"))
    try:
        alone, wav = {**spec, "songs": [], "sounds": []}, tmp / "takes.wav"
        r = run(["ffmpeg", "-v", "error", "-y"] + take_inputs(spec) + ["-filter_complex",
                 audio_graph(alone, len(spec["picture"]), 0.0, line_levels(spec)), "-map", "[mix]", "-ar", str(SR), "-ac",
                 "1", wav])
        if r.returncode:
            die(f"the takes' sound could not be laid: {r.stderr.strip()[:300]}")
        return pcm(wav)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def level_unused(spec):
    """Words for song.level points that do nothing — the next point is at or before the song's entry, so the level
    there runs from that next point — else None."""
    s = spec["songs"][0] if spec["songs"] else {}
    lv = s.get("level") or []
    idle = [p[0] for p, q in zip(lv, lv[1:]) if q[0] <= s["at"]]
    return (f"song.level points at {', '.join(f'{t:g}' for t in idle)} s do nothing: the song comes in at {s['at']:.2f} s"
            if idle else None)


def song_entry_quiet(spec):
    """Words when a song with a `level` comes in unheard, else None: its first 0.5 s from `at` as heard must stand over
    the takes' own sound there (as the render lays it: takes_as_rendered) and over START_DB. The song's own
    sound is judged as cut («the song comes in on time and on sound»); a knob may lift a quiet song, not bring it in
    under the room (a cold review: −24 dB at the entry passed as cut, the song came in unheard)."""
    if not spec["songs"] or not spec["songs"][0].get("level"):
        return None
    s, n = spec["songs"][0], int(round(spec["end"] * SR))
    a, b = int(s["at"] * SR), int((s["at"] + 0.5) * SR)
    heard = db(rms(songs_on_timeline(spec, n)[0][a:b]))
    room = db(rms(takes_as_rendered(spec)[a:b]))
    if heard > max(START_DB, room):
        return None
    under = f"the take's own sound there, {room:.0f} dB" if room > START_DB else f"{START_DB:g} dB"
    return (f"the song comes in at {heard:.0f} dB as heard (song.level {db(song_gain(s, np.array([s['at']]))[0]):+.0f} dB "
            f"at {s['at']:.2f} s), under {under} — creative-director starts song.level higher: the knob lifts a quiet "
            "song, it does not bring it in unheard")


def song_entry_problem(spec):
    """Where the song comes in, judged one way by intake and by check → words, or None. The second has one owner, the
    scenario's `song.enters_at`: the captions of its sung lines and the hero's line in its pause are timed to it, so
    `songs[0].at` is that second and is not moved by hand — a song moved to the voice's end passed while its karaoke
    stayed where the scenario put it (a cold review). The voice's end in the take (`opening_in_take` through
    `keep`) is another skill's measure of the same moment: the song comes in from -LINE_OWNED_TOL to +OPENING_GAP_MAX
    after it (CUE_DELAY[1] more with a touch that starts it, `song.cue`), or the two hand-offs disagree and the one that
    is wrong is fixed — never the spec."""
    if not spec["songs"]:
        return None
    first, due = spec["songs"][0]["at"], (spec.get("_handoff") or {}).get("enters_at")
    if due is not None and abs(first - due) > 1 / spec.get("fps", 24) + 1e-6:
        return (f"songs[0].at {first:.2f} s, the scenario's song.enters_at {due:.2f} s — the song's second is the "
                f"scenario's: the sung lines' captions and the line's pause are timed to it; set songs[0].at back to "
                f"{due:g} in the spec (a repeated `ve intake` keeps the spec as it is), and a gap after the opening goes "
                "back to the skill named for it, not into the spec")
    ln = opening_line(spec)
    if ln is None or "end" not in ln:
        return None
    at = first if due is None else due   # the gap from the scenario's second, not from songs[0].at within its frame:
    gap = round(at - ln["end"], 3)       # else 2.96 passed where intake failed 3.00. Hundredths: 2.45 − 2.40 is 0.05
    cue = (spec.get("_handoff") or {}).get("cue")
    most = OPENING_GAP_MAX + (CUE_DELAY[1] if cue is not None else 0)
    if -LINE_OWNED_TOL <= gap <= most:
        return None
    return (f"the song comes in at {at:.2f} s (the scenario's song.enters_at), the opening's voice ends at "
            f"{ln['end']:.2f} s in the take — " +
            (f"{gap:.2f} s with no voice and no song" if gap > 0 else f"the song starts {-gap:.2f} s over the voice") +
            f" (it comes in within {most:g} s after it" + (", the touch that starts it between them" if cue is not None
                                                           else "") + "): the take's seconds wrong — seedance-video "
            "`sv handoff` (opening_in_take); the plan wrong — creative-director " +
            ("moves the touch (song.cue) and with it song.enters_at, 0.5–1 s after the touch, the take following the plan"
             if cue is not None else "sets opening.end and song.enters_at to where the voice ends") +
            ", its captions with them; then `ve intake`")


SUBTITLE_KINDS = ("line", "bare")   # the kinds a spoken line's subtitle is drawn in: `line`, or `bare` when a sample's
                                    # style sets lines so (references/style-card.md); a caption opening with «♪» is sung
SUBTITLE_FIX = {   # who fixes it, by what is wrong
    "none": "creative-director adds it to `captions`",
    "lack": "creative-director gives the caption the line's words",
}


def subtitle_problem(ln, key, captions):
    """(what is wrong — a key of SUBTITLE_FIX, words) for a spoken line of the scenario (the opening, the hero's line)
    without its subtitle, else None. The subtitle: captions of a SUBTITLE_KINDS kind over its seconds (any overlap),
    not sung (no «♪»), whose words together carry all the line's words — split over captions one after another is fine,
    as the render's own advice for a long caption says. When it shows is not judged here."""
    who = "opening" if key == "opening" else "hero's line"
    head = f"the {who} «{ln['text'][:30]}» at {ln['t']:.2f}–{ln['end']:.2f} s"
    words, kind = set(norm_words(ln["text"])), " or ".join(f"`{k}`" for k in SUBTITLE_KINDS)

    def spoken(c):
        return c.get("kind", "plate") in SUBTITLE_KINDS and not c["text"].lstrip().startswith("♪")
    over = [c for c in captions if spoken(c) and c["t"] < ln["end"] and c["end"] > ln["t"]
            and words & set(norm_words(c["text"]))]
    lack = words - {w for c in over for w in norm_words(c["text"])}
    if over and not lack:
        return None
    if over:
        return "lack", f"{head}: the {kind} captions over it lack the words {', '.join(sorted(lack))}"
    other = next((c for c in captions if c["t"] < ln["end"] and c["end"] > ln["t"] and not spoken(c) and
                  words <= set(norm_words(c["text"].replace("|", " ")))), None)
    return "none", f"{head} has no subtitle — no {kind} caption over its seconds with its words" + (
        f"; the `{other.get('kind', 'plate')}` caption with its words is no subtitle" if other else "")


def uncaptioned(spec):
    """[(line, scenario key, words with the fix)] for each spoken line of the scenario without its subtitle
    (subtitle_problem): every spoken line is subtitled — the opening once went out without one."""
    out = []
    for ln, key, _ in scenario_lines(spec):
        miss = subtitle_problem(ln, key, spec["captions"])
        if miss:
            out.append((ln, key, f"{miss[1]} — {SUBTITLE_FIX[miss[0]]}"))
    return out


def handoff_captions(spec):
    """The captions of <reel>/handoff-cd.json as intake draws them, or None without a readable hand-off."""
    try:
        cd = json.loads((Path(spec["_dir"]).parent / "handoff-cd.json").read_text())
        return [caption_from_handoff(c) for c in cd["captions"]]
    except (OSError, ValueError, KeyError, TypeError, SystemExit):
        return None


def end_call_missing(spec):
    """The end card carries the ending phrase (`post.send_call`, «Send this to your sister.», a project
    decision): a plate or question on screen when the captions end holds its words → words, or None. The end is the
    captions' — the take runs longer than the scenario (its length is rounded up) until step 2 sets `end`. The card's words
    are the project's (its profile, through creative-director's captions); editing writes none. A reel about a loss has no
    phrase and no card."""
    call = ((spec.get("_handoff") or {}).get("post") or {}).get("send_call")
    if not call or not spec["captions"]:
        return None
    last_end = max(c["end"] for c in spec["captions"])
    last = [c for c in spec["captions"] if c.get("kind", "plate") in ("plate", "question") and
            c["end"] >= last_end - CAPTION_HOLE]
    if any(set(norm_words(call)) <= set(norm_words(c["text"])) for c in last):
        return None
    return (f"creative-director: post.send_call «{call}», and no plate on screen at the end carries it "
            f"({'; '.join(repr(c['text'][:40]) for c in last) or 'none there'}) — the end card says the ending phrase")


def cuts_in_reel(sv):
    """The take hand-off's `cuts_in_take` in the reel's seconds, through its `keep`; a cut in a part left out is none."""
    keep = [tuple(k) for k in sv.get("keep") or []]
    return [round(t, 2) for t in (take_to_reel(keep, c) for c in sv.get("cuts_in_take") or []) if t is not None]


def take_to_reel(keep, t):
    """A take second → the reel second, through the kept pieces laid end to end; None if t is cut out."""
    pos = 0.0
    for a, b in keep:
        if a <= t <= b:
            return pos + t - a
        pos += b - a
    return None


def handoff_sum(cd, sv, reel):
    """What of the two hand-off files shapes the spec, as one short checksum (`_handoff.sha256`): the captions, the
    opening and the line, the song with its words and where it comes in, the take and its kept seconds, both lines in the
    take, the cartoon — and the bytes of the files
    they name, since cut_song.py rewrites the song and its words in place. The post, spend, gates, prompt and scenario
    are not in it, nor the song's level (render and check read it from the hand-off each time): a change there keeps the
    spec with its hand edits."""
    import hashlib
    song = cd.get("song") or {}
    h = hashlib.sha256(json.dumps([cd.get("captions"), cd.get("line"), {k: v for k, v in song.items() if k != "level"},
                                   sv.get("take"), sv.get("keep"),
                                   sv.get("line_in_take"), sv.get("cartoon"), cd.get("opening"), sv.get("opening_in_take")],
                                  sort_keys=True, ensure_ascii=False).encode())
    for name in (song.get("file"), song.get("words"), sv.get("take"), sv.get("cartoon")):
        path = (reel / name).expanduser() if name else None
        if path and path.is_file():
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
        else:
            h.update(b"-")
    return h.hexdigest()[:16]


def handoff_row(rep, spec):
    """The check's first row: the spec stands on the hand-off beside it (<reel>/handoff-*.json, the spec in <reel>/edit/).
    Render → check after a re-cut song or a re-handed take played the new song under the old seconds and failed nothing;
    a spec without the mark (written by hand, or drafted before it) is not let through either."""
    what, want = "the spec stands on the current hand-off", (spec.get("_handoff") or {}).get("sha256")
    reel = Path(spec["_dir"]).parent
    if not any((reel / f"handoff-{k}.json").exists() for k in ("cd", "sv")):   # a one-off edit (operations.md)
        rep.add("SKIP", what, f"no hand-off files in {reel}: a spec written by hand for a one-off edit")
        return
    if not want:
        rep.add("FAIL", what, "the spec has no `_handoff.sha256` (written by hand, or drafted before this check) — "
                "`ve intake` again: a fresh spec is drafted, this one kept beside it")
        return
    reel = Path(spec["_dir"]).parent
    try:
        cd, sv = (json.loads((reel / f"handoff-{k}.json").read_text()) for k in ("cd", "sv"))
    except (OSError, ValueError) as e:
        rep.add("FAIL", what, f"no readable hand-off files in {reel} ({e}) — `ve intake` again from the reel folder")
        return
    same = handoff_sum(cd, sv, reel) == want
    cuts = "cuts" not in spec["_handoff"] or "keep" not in sv or spec["_handoff"]["cuts"] == cuts_in_reel(sv)   # the shots
    rep.add("PASS" if same and cuts else "FAIL", what, "captions, line, song, take and its cuts as at intake" if same and
            cuts else "the hand-off changed since intake (captions, line, song, words, take or cartoon) — `ve intake` "
            "again: the fresh spec is drafted, this one kept beside it" if not same else
            f"the take's cuts_in_take are at {cuts_in_reel(sv)} s of the reel, the spec counts the shots by "
            f"{spec['_handoff']['cuts']} — `ve intake` again: the spec is kept, its cuts refreshed")


def spec_changes(old, new):
    """What a fresh draft changes against the spec it replaces, in words: captions and lines matched by their text (y, x
    and size are the editor's and not compared), the picture, the songs, the cartoon."""
    out = []

    def secs(c):
        return f"{c[1]}–{c[2]} s" if c[1] is not None else "seconds from the hand-off"

    def by_text(name, was, now):
        came = [c for c in now if c not in was]
        for c in [c for c in was if c not in now]:
            to = next((n for n in came if n[0] == c[0]), None)
            if to:
                came.remove(to)
            out.append(f"{name} «{c[0][:30]}» " + (f"{secs(c)} → {secs(to)}" + (f", {c[3]} → {to[3]}" if c[3] != to[3]
                                                                                else "") if to else
                                                  f"{secs(c)} is not in the hand-off"))
        out.extend(f"{name} «{c[0][:30]}» new, {secs(c)}" for c in came)
    for name, key in (("caption", "captions"), ("line", "lines")):
        by_text(name, *([(str(c.get("text")).replace("\n", " "), c.get("t"), c.get("end"), c.get("kind"))
                         for c in s.get(key) or []] for s in (old, new)))
    said = {"picture": lambda v: ", ".join(f"{p['take']} {p['from']}–{p['to']} s" for p in v),
            "songs": lambda v: ", ".join(f"{s['file']} at {s['at']} s, words {s.get('words')}" for s in v),
            "screen": lambda v: v["cartoon"]}
    for key, words in said.items():
        if old.get(key) != new.get(key):
            out.append(f"{key}: {words(old[key]) if old.get(key) else 'none'} → {words(new[key]) if new.get(key) else 'none'}")
    return out


def cmd_intake(a):
    """Step 1: both hand-off files complete and holding nothing unknown, then a spec drafted from them, its top captions
    placed over the heads, the line judged by the sung words under it and by its level over the song. A spec drafted from the same hand-off
    (handoff_sum) is kept with what was set in it since; when the hand-off changed, the old spec is kept beside the fresh
    one as spec.old-N.json and the changes are printed — an old spec kept in silence carried a removed caption and old
    seconds into the reel."""
    reel = Path(a.reel).expanduser().resolve()
    files = {k: reel / f"handoff-{k}.json" for k in ("cd", "sv")}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        die("no hand-off file " + ", ".join(missing) + " — the skill that owes it has not finished (handoff-cd.json: "
            "creative-director, handoff-sv.json: seedance-video)")
    cd, sv = (json.loads(files[k].read_text()) for k in ("cd", "sv"))
    bad = unknown_fields(cd, "creative-director") + unknown_fields(sv, "seedance-video") + handoff_problems(cd, sv, reel)
    for b in bad:
        print(f"FAIL  {b}")
    if bad:
        die(f"{len(bad)} hole(s) in the hand-off — back to the skill named, nothing is guessed here")
    edit = reel / "edit"
    edit.mkdir(exist_ok=True)
    spec_path = edit / "spec.json"

    def rel(path):
        return os.path.relpath((reel / path).expanduser().resolve(), edit)
    keep = [tuple(k) for k in sv["keep"]]
    spec = {"size": [480, 854], "fps": take_fps((reel / sv["take"]).expanduser()), "out": "reel-v1.mp4",
            "take_highpass_hz": take_highpass(sv), **({"look": take_look(sv)} if take_look(sv) else {}),
            "picture": [{"take": rel(sv["take"]), "from": k0, "to": k1} for k0, k1 in keep],
            "songs": [{"file": rel(cd["song"]["file"]), "at": cd["song"]["enters_at"], "song_at": 0,
                       "words": rel(cd["song"]["words"])}] if cd.get("song") else [],
            "lines": [], "captions": [caption_from_handoff(c) for c in cd["captions"]],
            "_handoff": {"scenario": rel(cd["scenario"]), "gates": rel(sv["gates"]), "post": cd["post"],
                         "hook_code": cd["hook_code"], "shots": len(cd["shots"]),
                         "cuts": cuts_in_reel(sv),
                         "opening": (cd.get("opening") or {}).get("text"), "line": (cd.get("line") or {}).get("text"),
                         "enters_at": (cd.get("song") or {}).get("enters_at"), "cue": (cd.get("song") or {}).get("cue"),
                         "spend_usd": {"creative-director": cd["spend_usd"], "seedance-video": sv["spend_usd"]},
                         "sha256": handoff_sum(cd, sv, reel)}}
    for key in ("opening", "line"):   # their seconds are not written: render and check take them from the take's hand-off
        if cd.get(key):
            spec["lines"].append({"text": cd[key]["text"]})
    if sv.get("cartoon"):
        spec["screen"] = {"cartoon": rel(sv["cartoon"]), "offset": 0}
        spec["sounds"] = [{"file": rel(sv["cartoon"]), "at": 0, "steady": True}]
    ready = prepared(json.loads(json.dumps(spec)), edit)
    how = None if ready["_line_owner"] else song_end(ready, intake=True)
    trim = None
    if how and how[0] == "trim":   # the take runs past the song by creative-director's rounding: the reel ends with it
        trim = (how[1], ready["end"])
        spec["end"] = trim[0]
        ready = prepared(json.loads(json.dumps(spec)), edit)
    if ready["_line_owner"]:
        die("; ".join(ready["_line_owner"]))
    late = [f"FAIL  {p}" for p in [opening_late(ready), song_entry_problem(ready), song_entry_quiet(ready),
                                    end_call_missing(ready), how and how[0] != "trim" and how[1]]
            + [p for _, _, p in uncaptioned(ready)]
            + [f"a caption on screen all the time: {p}" for p in caption_timing(ready["captions"], ready["end"])] if p]
    for p in late:
        print(p)
    if level_unused(ready):
        print(f"WARN  {level_unused(ready)}")
    over = False
    for ln in ready["lines"] if ready["songs"] else []:   # the one criterion of check: the sung words under the line
        sung = sung_under(ready, ln["t"], ln["end"])
        over = over or sung is None or bool(sung)
        print(f"line «{ln['text'][:30]}» at {ln['t']:.2f}–{ln['end']:.2f} s of the reel: " +
              (f"FAIL  {WORDS_OWED}" if sung is None else f"FAIL  {over_song(sung, line_shift(ready, ln))}"
               if sung else "no sung word under it"))
    quiet = False   # the line against the song, before anything is rendered: what render sets from this draft
    for ln, lv in zip(ready["lines"], line_levels(ready) if ready["songs"] and not over else []):
        mute = not lv.get("alone") and lv["over_db"] is None
        lost = not lv.get("alone") and not mute and lv["over_db"] < 0
        quiet = quiet or mute or lost
        print(("FAIL  " if mute or lost else "") + level_words(ready, ln, lv) + (
              " — the takes are muted or the line's seconds are wrong: seedance-video `sv handoff … --line-at T0-T1`"
              if mute else f" — {LOST_LINE}" if lost else "" if lv.get("alone") or lv["over_db"] >= VOICE_MIN else
              f"; WARN under {VOICE_MIN:+g}: {QUIET_LINE}"))
    heads = over_heads(ready)
    if heads is None:
        die("no face detector — run with --with pyobjc-framework-Vision: intake places the top captions over the heads")
    for i, y, head, where in heads:
        spec["captions"][i]["y"] = y
        print(f"caption «{spec['captions'][i]['text'][:30]}»: y {y} — {where} (its top at {head:.2f} of the height)")
    old = json.loads(spec_path.read_text()) if spec_path.exists() else None
    if old and (old.get("_handoff") or {}).get("sha256") == spec["_handoff"]["sha256"]:
        fresh = {**old["_handoff"], **spec["_handoff"]}   # the post, spend, gates may change without touching the spec
        if fresh != old["_handoff"]:
            spec_path.write_text(json.dumps({**old, "_handoff": fresh}, ensure_ascii=False, indent=1))
        print(f"{spec_path} kept: drafted from the same captions, line, song and take, with what was set in it since")
        if spec.get("look") and not old.get("look"):   # drafted before the look, or taken out by hand: said
            print('the kept spec has no `look`: its picture is finished as the take is — `"look": "phone"` for the '
                  "phone-video finish")
        if old.get("look") and not spec.get("look"):   # drafted before Seedance takes were left as they are, or set by hand
            print("the kept spec has `look` over a Seedance take: a fresh draft would not (take_look) — take the key out "
                  "unless it was set on purpose")
        if trim and old.get("end") != trim[0]:
            print(f"WARN  the kept spec ends at {old.get('end', trim[1])} s, the song at {trim[0]:.2f} s: set `end` to "
                  f"{trim[0]:g} — the fresh draft would")
    else:
        if old:
            changes = spec_changes(old, spec) or ["captions, line, picture and songs read the same — a file they name "
                                                  "(song, words, take) changed in place, or the spec had no mark"]
            hand = sorted(k for k in old if not k.startswith("_") and old[k] != spec.get(k) and
                          k not in ("captions", "lines", "picture", "songs", "screen")) + ["the captions' y and x"]
            n = 1
            while (edit / f"spec.old-{n}.json").exists():
                n += 1
            spec_path.rename(edit / f"spec.old-{n}.json")
            print(f"{spec_path.name} was not drafted from this hand-off: kept as spec.old-{n}.json, a fresh spec written. "
                  "The old spec against the fresh one:")
            for c in changes:
                print(f"  {c}")
            print(f"What was set by hand in the old spec ({', '.join(hand)}) is not carried over: copy from "
                  f"spec.old-{n}.json what still holds")
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=1))
        print("look: phone — the finish lays the phone-video look on the picture under the captions (LOOKS); a cartoon "
              "or a clean graphic: take `look` out of the spec" if spec.get("look") else
              "no look: a Seedance take is finished as it is (take_look)")
        print(f"spec draft → {spec_path}")
        if trim:
            print(f"end {trim[0]:g} s: the reel ends with the song — the take's last {trim[1] - trim[0]:.2f} s of picture "
                  "are dropped (the take is rounded up past the song)")
    print("NOT READY — the line is over sung words" if over else
          "NOT READY — the line will not be heard" if quiet else
          f"NOT READY — {len(late)} FAIL above" if late else "READY for step 2")
    sys.exit(1 if over or quiet or late else 0)


FINAL_FILES = ("reel.mp4", "reel.check.txt", "caption-instagram.txt", "caption-facebook.txt", "first-comment.txt")
ABOUT = "about-reel.txt"        # what the user reads about the reel: the opening's type, its shots, the end, spend, WARNs
PLAN_FIELDS = "plan-fields.json"  # {hook_code, shots} for your publishing step's plan item


SPEND_WORDS = {"lyrics": "lyrics", "music": "music", "first_frame": "first-frame photo"}


def spend_lines(spend):
    """The spend of the two hand-offs → (printed lines, lines for «about-reel.txt»): the script's part by its keys (lyrics,
    music, first_frame…), the take by the model that was paid with its earlier tries, the cartoon on its own, the sum.
    A MAGI-2 take once went to the user as «seedance-video» and the first frame's photo was not named. Only
    what the hand-offs carry is counted, and the line says so."""
    def usd(v):
        return sum(x for x in (v.values() if isinstance(v, dict) else [v])
                   if isinstance(x, (int, float)) and not isinstance(x, bool))
    cd, sv = spend.get("creative-director"), spend.get("seedance-video")
    parts, owner = [], []
    if cd is not None:
        keys = [k for k, x in (cd.items() if isinstance(cd, dict) else []) if isinstance(x, (int, float)) and x]
        parts.append(("script" + (f" ({', '.join(keys)})" if keys else ""), usd(cd)))
        owner.append(("scenario" + (f" ({', '.join(SPEND_WORDS.get(k, k) for k in keys)})" if keys else ""), usd(cd)))
    if sv is not None:
        sv = sv if isinstance(sv, dict) else {"take": sv}
        model = sv.get("model") or "seedance-video"
        cartoon = sv.get("cartoon") if isinstance(sv.get("cartoon"), (int, float)) else 0
        before = sv.get("takes_before") or 0
        take = usd({k: v for k, v in sv.items() if k != "cartoon"})
        parts.append((f"take {model}" + (f" (earlier tries ${before:.2f})" if before else ""), take))
        owner.append((f"shoot {model}" + (f" (of which earlier attempts ${before:.2f})" if before else ""), take))
        if cartoon:
            parts.append(("cartoon", cartoon))
            owner.append(("cartoon", cartoon))
    for who, v in spend.items():
        if who not in ("creative-director", "seedance-video"):
            parts.append((who, usd(v)))
            owner.append((who, usd(v)))
    total = sum(x for _, x in parts)
    return ([f"spend in the hand-offs: {', '.join(f'{w} ${x:.2f}' for w, x in parts)} — ${total:.2f} in all"],
            [f"Spent on the hand-offs to the edit: {', '.join(f'{w} ${x:.2f}' for w, x in owner)} — total ${total:.2f}"])


def cmd_final(a):
    """The last step: the folder handed to the user holds everything, the reel is the published size and its check is a
    READY not older than the reel. Then what the user is told with it: the spend and every WARN of that check."""
    d = Path(a.folder).expanduser().resolve()
    bad = [f"no {f}" for f in FINAL_FILES if not (d / f).exists() or not (d / f).stat().st_size]
    if (d / "reel.mp4").exists() and frame_size(d / "reel.mp4") != FINAL_SIZE:
        bad.append(f"reel.mp4 is {'×'.join(map(str, frame_size(d / 'reel.mp4')))}, not {FINAL_SIZE[0]}×{FINAL_SIZE[1]}")
    rows = [ln for ln in (d / "reel.check.txt").read_text().splitlines() if ln.strip()] if (d / "reel.check.txt").exists() else []
    if rows and rows[-1].strip() != "READY":
        bad.append("reel.check.txt does not end with READY — `ve finish` again after the fix")
    elif rows and (d / "reel.mp4").exists() and (d / "reel.check.txt").stat().st_mtime < (d / "reel.mp4").stat().st_mtime:
        bad.append("reel.mp4 is newer than its check — `ve finish` again")
    for b in bad:
        print(f"FAIL  {b}")
    spec = d.parent / "edit" / "spec.json"
    hand = (json.loads(spec.read_text()).get("_handoff") or {}) if spec.exists() and not bad else {}
    cd = d.parent / "handoff-cd.json"   # the plan's fields as the scenario says them now, not as intake copied them: a code
    if hand and cd.exists():            # changed after intake went to the publishing plan stale (a cold review)
        cd = json.loads(cd.read_text())
        hand = {**hand, "hook_code": cd.get("hook_code"), "post": cd.get("post"),
                "opening": (cd.get("opening") or {}).get("text"), "shots": len(cd.get("shots") or [])}
    spend, said, owner_said = hand.get("spend_usd"), [], []
    if spend:
        said, owner_said = spend_lines(spend)
    warns = [ln for ln in ([] if bad else rows) if ln.startswith("WARN")]
    for ln in said + warns:
        print(ln)
    if not bad and hand.get("hook_code"):   # what a publishing plan and its report group the reels by
        # measured on the finished reel by the detector `ve cuts` runs on any video, so that other reels can be counted
        # with the same ruler (numbers of one ruler compare), and, as in `ve check`, a cut the reel's plan expects
        # confirmed near its second (a MAGI-2 take's cut after a blurred pass: 9 shots said of 10); the
        # scenario's count is the plan. A soft cut nobody planned (one test reel: 4 against the scenario's 5)
        # stays visible: the scenario's count beside it here and the WARN of `ve check`
        shots = measure_cuts(d / "reel.mp4", planned_cuts(load_spec(spec)))["count"] + 1
        item = {"hook_code": hand["hook_code"], "shots": shots}
        (d / PLAN_FIELDS).write_text(json.dumps(item, ensure_ascii=False) + "\n")
        call = (hand.get("post") or {}).get("send_call")
        (d / ABOUT).write_text("\n".join(
            [f"Opening type: {hand['hook_code']}", f"Shots in the reel: {shots} — cut counter" +
             (f" (scenario: {hand['shots']})" if hand.get("shots") and hand["shots"] != shots else ""),
             f"Opening: «{hand['opening']}»" if hand.get("opening") else "Opening: no line",
             f"Ending: {call}" if call else "Ending: no call to send"]
            + owner_said + (["Check warnings:"] + warns if warns else []))
            + "\n")
        print(f"hook {hand['hook_code']}, {shots} shots → {d / ABOUT}, {d / PLAN_FIELDS} (your publishing step can read it)")
    print("READY to hand over" if not bad else f"NOT READY — {len(bad)} FAIL")
    sys.exit(1 if bad else 0)


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(prog="ve.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("intake", help="the hand-off files of creative-director and seedance-video → a spec draft")
    i.add_argument("reel", help="the reel folder holding handoff-cd.json and handoff-sv.json")
    r = sub.add_parser("render", help="spec → the draft mp4")
    r.add_argument("spec")
    r.add_argument("--out")
    k = sub.add_parser("check", help="the finished file against the spec")
    k.add_argument("spec")
    k.add_argument("--video")
    k.add_argument("--sheet", action="store_true", help="also one sheet of frames to look at before READY")
    k.add_argument("--style", help="a style card (ve style sample.mp4 --out card.json): the file measured against it")
    k.add_argument("--payoff", type=float, help="our payoff second, compared when the card has one")
    k.add_argument("--final", action="store_true", help="the published file: also its size, 1080×1920")
    f = sub.add_parser("finish", help="1080×1920 for publishing in one encode, then check --final")
    f.add_argument("spec")
    f.add_argument("--out", required=True, help="the published file, e.g. ../final/reel.mp4")
    fi = sub.add_parser("final", help="the folder handed to the user: files, size, a fresh READY; prints spend and WARNs")
    fi.add_argument("folder")
    v = sub.add_parser("view", help="pages of frames sized so Claude sees them pixel for pixel")
    v.add_argument("video")
    v.add_argument("--spec", help="adds the first and last frame, both sides of every cut")
    v.add_argument("--every", type=float, default=1.0, help="seconds between frames (0 = only the named moments)")
    v.add_argument("--at", type=float, nargs="*", help="extra moments, seconds")
    v.add_argument("--width", type=int, default=SHEET_W, help="px of a frame; 480 or 1080 for fingers and small print")
    v.add_argument("--from", dest="start", type=float, help="only frames from this second")
    v.add_argument("--to", dest="stop", type=float, help="only frames up to this second")
    v.add_argument("--crop", help="x0,y0,x1,y1 in shares of the frame: zoom into a part of it (with --width 480)")
    v.add_argument("--out", help="default: <video>.view.jpg in the current folder (never beside a take)")
    b = sub.add_parser("beats", help="beat grid of a song")
    b.add_argument("song")
    b.add_argument("--bpm", type=float)
    b.add_argument("--words", help="vendor words file (its «NNN BPM» style is used as the tempo hint)")
    y = sub.add_parser("style", help="rare task: measure a sample reel into a style card, or any file against a card")
    y.add_argument("video")
    y.add_argument("--out", help="write the sample's card here")
    y.add_argument("--card", help="measure the video against this card instead")
    y.add_argument("--name")
    y.add_argument("--source", help="where the sample came from (a URL)")
    y.add_argument("--payoff", type=float)
    y.add_argument("--ignore", action="append", default=[],
                   help="regex of text that is part of the picture (a sign, a shirt): kept out of the caption rows")
    y.add_argument("--save", help="with --card: also write our measured card here")
    c = sub.add_parser("cuts", help="the cuts and shots of any video (ours, a take, a competitor's hit), one command")
    c.add_argument("video")
    c.add_argument("--sheet", help="also write the frames before | after every cut here (a .jpg)")
    c.add_argument("--json", action="store_true", help="one JSON line: count, shots, times, shot lengths, sheet pages")
    a = ap.parse_args(argv)
    {"intake": cmd_intake, "render": cmd_render, "check": cmd_check, "finish": cmd_finish, "final": cmd_final,
     "view": cmd_view, "beats": cmd_beats, "style": cmd_style, "cuts": cmd_cuts}[a.cmd](a)


if __name__ == "__main__":
    main()
