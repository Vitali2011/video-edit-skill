#!/usr/bin/env python3
"""Sound-and-picture check of a finished video: does the sound start at once, where are the gaps,
which words are heard on which second, and what the picture shows on that second.

    python3 av_check.py reel.mp4                              # loudness timeline + frame sheet
    python3 av_check.py reel.mp4 --song song.mp3 --start 12.5 # + sung words: the song from its 12.5 s at video 0
    python3 av_check.py reel.mp4 --song song.mp3 --start -2   # the song starts 2 s into the video
    python3 av_check.py reel.mp4 --speech                     # + words recognised in the mix (spoken lines)

Sung words are read from the clean song file and shifted to video time: recognition on the finished
mix misses singing under music (tested on three reels), it only catches spoken lines.

Prints a second-by-second table (loudness dBFS, words heard) and writes <name>.av-sheet.jpg:
frames one per second, left to right, top to bottom, starting at second 0. Read the sheet with
the table side by side: the reaction should follow the line it answers, not come before it.
Free and local: ffmpeg; words via faster-whisper if it is installed.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SILENT_DB = -50.0   # quieter than this for a whole second = the viewer hears nothing
QUIET_DB = -35.0    # quieter than this = barely audible on a phone


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def loudness(path: Path) -> dict:
    """RMS level per whole second, dBFS."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-af",
         "aresample=16000,asetnsamples=n=16000,astats=metadata=1:reset=1,"
         "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
         "-f", "null", "-"],
        capture_output=True, text=True,
    )
    levels, t = {}, None
    for line in p.stdout.splitlines():
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            t = int(float(m.group(1)))
        m = re.search(r"RMS_level=(-?[\d.]+|-inf)", line)
        if m and t is not None:
            v = m.group(1)
            levels[t] = -120.0 if v == "-inf" else float(v)
    return levels


def words(path: Path, model: str, shift: float = 0.0, clip: tuple = None) -> list:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("faster-whisper not installed: words skipped", file=sys.stderr)
        return []
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = m.transcribe(str(path), word_timestamps=True, vad_filter=False)
    out = []
    for s in segs:
        for w in s.words or []:
            if clip and not clip[0] <= w.start < clip[1]:
                continue
            out.append((w.start + shift, w.word.strip()))
    return out


def sheet(path: Path, out: Path, secs: int) -> None:
    cols = 5
    rows = (secs + cols - 1) // cols
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf",
         f"fps=1,scale=200:-2,tile={cols}x{rows}", "-frames:v", "1", str(out)],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--song", help="clean song audio used in the video")
    ap.add_argument("--start", type=float, default=0.0,
                    help="song second at video 0; negative = the song starts that many seconds into the video")
    ap.add_argument("--speech", action="store_true", help="also recognise words in the finished mix (spoken lines)")
    ap.add_argument("--model", default="base", help="faster-whisper model (default base)")
    ap.add_argument("--out", help="folder for the sheet (default: next to the video)")
    a = ap.parse_args()

    v = Path(a.video).expanduser()
    out_dir = Path(a.out).expanduser() if a.out else v.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    secs = int(round(duration(v)))
    lv = loudness(v)
    ws = []
    if a.song:
        start = max(a.start, 0.0)
        ws += [(t, "♪" + w) for t, w in words(Path(a.song).expanduser(), a.model,
                                               shift=-a.start, clip=(start, start + secs))]
    if a.speech:
        ws += [(t, "🗣" + w) for t, w in words(v, a.model)]
    ws.sort()
    sheet_path = out_dir / f"{v.stem}.av-sheet.jpg"
    sheet(v, sheet_path, secs)

    by_sec = {}
    for t, w in ws:
        by_sec.setdefault(int(t), []).append(w)

    print(f"| sec | dBFS | heard |\n|---|---|---|")
    for s in range(secs):
        db = lv.get(s)
        mark = "" if db is None or db > QUIET_DB else (" SILENT" if db <= SILENT_DB else " quiet")
        print(f"| {s} | {'' if db is None else round(db)}{mark} | {' '.join(by_sec.get(s, []))} |")

    first = next((s for s in range(secs) if lv.get(s, -120) > SILENT_DB), None)
    gaps = [s for s in range(secs) if lv.get(s, -120) <= SILENT_DB]
    print(f"\nfirst audible second: {first}")
    print(f"silent seconds: {gaps or 'none'}")
    print(f"frame sheet: {sheet_path} (one frame per second, left to right, from second 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
