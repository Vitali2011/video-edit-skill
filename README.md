# AI video editing skill for Claude Code — assemble and check vertical Reels, TikTok and Shorts with ffmpeg

**A Claude Code skill (Agent Skill) that edits short vertical videos: it lays the song and captions over an AI video
take, builds the 1080x1920 file with ffmpeg and then checks the finished file the way a strict editor would — for
creators and small brands publishing Reels, TikTok and YouTube Shorts.**

Most AI video editors stop at "render done". This one treats the render as a draft and measures the result: does the
song come in on the right second, is the spoken line heard over the music, does every caption stay inside the safe
zone and off people's faces, is the loudness even at −14 LUFS, are there as many cuts as the scenario planned. It
writes a contact sheet for the parts a number cannot judge, finishes at 1080x1920, writes the post captions and the
first comment by your profile, and hands you one `final/` folder. Everything runs locally and for free.

## Made with this pipeline

Real reels from [Write a Song for Me](https://www.instagram.com/writeasongforme/), a personalized-song gift brand, made
with earlier versions of these three skills: the scenario and the song cut by creative-director, the takes on
Seedance 2.5 by seedance-video, the assembly and captions by video-edit. The previews are 8 silent seconds; click one
to watch the reel with sound on Instagram. All reels: [@writeasongforme](https://www.instagram.com/writeasongforme/).

<table>
<tr>
<td align="center" width="33%"><a href="https://www.instagram.com/reel/Dfz3mNnCI1j/"><img src="https://raw.githubusercontent.com/Vitali2011/video-creative-director-skill/main/docs/examples/grandpa-radio.gif" width="240" alt="Grandpa thinks it's the radio — AI short video made with Claude Code and Seedance 2.5"></a><br><b>Grandpa thinks it's the radio</b><br>A grandson's song for his grandpa's 80th, played in the truck</td>
<td align="center" width="33%"><a href="https://www.instagram.com/reel/Dfim7rbjMKM/"><img src="https://raw.githubusercontent.com/Vitali2011/video-creative-director-skill/main/docs/examples/soldier-home.gif" width="240" alt="Dad doesn't know I'm home — AI short video made with Claude Code and Seedance 2.5"></a><br><b>Dad doesn't know I'm home</b><br>A soldier surprises his dad while a singer performs the song</td>
<td align="center" width="33%"><a href="https://www.instagram.com/reel/DgRKG81o0u5/"><img src="https://raw.githubusercontent.com/Vitali2011/video-creative-director-skill/main/docs/examples/trucker-last-day.gif" width="240" alt="His last day trucking — AI short video made with Claude Code and Seedance 2.5"></a><br><b>His last day trucking</b><br>A son's song for his dad's final run</td>
</tr>
</table>

## Part of a 3-skill AI short-video pipeline

```mermaid
flowchart LR
    A["creative-director<br/>brief → scenario, song cut,<br/>3D previz, cold review"] -- "handoff-cd.json" --> B["seedance-video<br/>prompt, lint, price,<br/>generate on Seedance 2.5,<br/>frame review"]
    B -- "handoff-sv.json" --> C["video-edit<br/>(this repo)<br/>assemble, captions, checks,<br/>1080×1920, post copy"]
    C --> D["final/"]
```

| Skill | What it does | Repo |
|---|---|---|
| creative-director | Brief → scenario → lyrics → music cut timed to the sung words → Blender previz → cold review → `handoff-cd.json` | https://github.com/Vitali2011/video-creative-director-skill |
| seedance-video | Writes the Seedance 2.5 prompt, lints it, prices it, generates after your yes, reviews the take frame by frame → `handoff-sv.json` | https://github.com/Vitali2011/seedance-video-skill |
| **video-edit** (this repo) | Assembles the reel from both hand-offs, checks the finished file, finishes at 1080×1920, writes the post copy | https://github.com/Vitali2011/video-edit-skill |

## Install

All three side by side (recommended — the skills read each other's files through `~/.claude/skills/<name>/`, so the
folder names must match the skill names):

```bash
git clone https://github.com/Vitali2011/video-creative-director-skill ~/.claude/skills/creative-director
git clone https://github.com/Vitali2011/seedance-video-skill ~/.claude/skills/seedance-video
git clone https://github.com/Vitali2011/video-edit-skill ~/.claude/skills/video-edit
```

Or with the [skills CLI](https://github.com/vercel-labs/skills), which puts Claude Code skills into `~/.claude/skills/`
(the `git clone` lines above are the route we test):

```bash
npx skills add Vitali2011/video-creative-director-skill -g -a claude-code
npx skills add Vitali2011/seedance-video-skill -g -a claude-code
npx skills add Vitali2011/video-edit-skill -g -a claude-code
```

This skill only: run the `video-edit` line of either block. Without the siblings you can still check a finished reel, count cuts, get a beat
grid, trim and insert pieces from a spec you write yourself (`references/operations.md`), fit a cartoon onto a TV
screen, retime a singer and edit by a style card; the full road reads the two hand-off files the siblings write.

One project only: clone into `<project>/.claude/skills/video-edit`. Claude Code picks skills up automatically
([Agent Skills in Claude Code](https://code.claude.com/docs/en/skills)).

For the post captions, copy `assets/profile.example.json` to `<project>/.claude/video-edit/profile.json` and write your
brand's rules into it (voice, hashtags, first comment, an optional humanizer command).

**Requirements**

- [uv](https://docs.astral.sh/uv/) — every command runs as `uv run --no-project --python 3.12 --with numpy --with scipy
  --with pillow --with librosa --with pyobjc-framework-Vision python scripts/ve.py …`; uv fetches Python 3.12 and the
  libraries itself.
- `ffmpeg` and `ffprobe` with libx264 (tested with ffmpeg 8.0.1). Captions are drawn with Pillow, so ffmpeg does not
  need `drawtext`.
- macOS for the full road: faces are found with Apple Vision (`pyobjc-framework-Vision`). See "Honest limits" for
  Linux and Windows.
- Optional: OpenCV for the TV-screen insert (`ve finish` brings it through uv when missing), `faster-whisper` (style
  cards, `av_check.py`), Demucs and MediaPipe (singer lip-sync).
- No API keys. If your profile names a humanizer that needs a key, keep it in your environment or `.env`; it is never
  printed or stored in this repository.

## Quick start

> **You:** The take and the song are ready in `reels/baker-5am/`. Edit my reel for Instagram.

Claude will:

1. Run `ve intake reels/baker-5am/` — read `handoff-cd.json` and `handoff-sv.json`, place the top caption just above
   the heads, measure whether the spoken line will be heard over the song, and write `edit/spec.json`, or stop and name
   the skill and the field that are wrong.
2. Render a 480×854 draft, run `ve check --sheet`, look at the contact sheet, and show you the draft.
3. Run `ve finish` — one encode to 1080×1920 with the captions drawn at that size, checked again: `READY`.
4. Write `caption-instagram.txt`, `caption-facebook.txt` and `first-comment.txt` by your profile and check their facts
   against the song and the scenario.
5. Run `ve final` and hand you `final/reel.mp4` with one line: what is in the reel, what the hand-offs spent, what the
   check warned about.

## What it does

- Assembles a vertical video from a JSON spec: take pieces, songs, extra sounds, spoken lines, captions, closing fade —
  frame-accurate, each piece's sound under its own picture.
- Automatic caption placement: a hook caption goes just above the highest head, or under the face when a close-up
  leaves no room; every caption is measured on its own pixels against the safe zone (14 % top, 35 % bottom, 6 % sides
  — Meta's Reels guide) and against the faces in every half-second of its window.
- Caption timing rules: always one caption on screen, at most two at once, no faster than 20 characters a second, a
  plate held as long as reading it aloud plus 1 s, karaoke lines timed by the scenario to the sung words, a subtitle
  for every spoken line.
- Loudness: one constant gain to −14 LUFS with a −2 dBTP limiter (no `loudnorm` pumping), the spoken line lifted until
  it is +6 dB over the music in the 1–4 kHz speech band, the music never dipped under it.
- Checks of the finished file: format (H.264, yuv420p, AAC, moov first), frame rate, no silent start, a voice in the
  first 3 s, the song entering on its second (0.5–1 s after a tap in frame), the song playing to the end, no sung word
  cut by the fade, the end card, shots against the scenario.
- Cut and shot counting for any video (`ve cuts`) with a before/after contact sheet; beat detection and a bar grid for
  a song (`ve beats`, librosa).
- 1080×1920 finish in one encode, with an optional "shot on a phone" look (calm colour, grain) for takes that look
  too clean.
- Rare tasks: a cartoon fitted onto a TV screen in a room take (`screen_fit.py`, OpenCV), a singer retimed to your
  recording with a lip-sync check (`retime_to_song.py`, `lipsync_check.py`, `av_check.py`), "edit it like this sample"
  style cards measured in numbers (`style_card.py`).
- Post captions and the first comment written by your project's profile, and a `final/` folder with `about-reel.txt`.

## Cost

Free. Everything runs on your machine with ffmpeg and Python libraries; the skill makes no paid or network API call.
The paid steps of the pipeline — music, the first-frame photo, the video take — happen in the sibling skills, and
`ve final` only prints what their hand-off files say they spent. A humanizer named in your profile is the one optional
cost here, at that tool's own price.

## Honest limits

- **Face detection needs macOS.** There is no fallback detector. On Linux and Windows drop `--with
  pyobjc-framework-Vision` (it installs only on macOS): `render`, `view`, `cuts` and `beats` work, but `intake` stops
  when it has to place a top caption over the heads, and every caption row of `check` and `finish` FAILs, because a
  gate that cannot be measured is not a pass. The offline tests replace the detector with a stand-in and run anywhere.
  Windows was not tested.
- Fonts: Arial and Apple Color Emoji on macOS, DejaVu Sans on Linux; name another font in the spec's `fonts`.
- Opinionated defaults built into `ve.py`: −14 LUFS, Meta's safe zone for every platform, a caption always on screen,
  an end card that starts with "Send this to …" (set `post.send_call` to `null` to skip it; the check then warns).
  Change a constant together with its test if your rules differ.
- Cuts only: no transitions, speed changes, picture-in-picture, colour grading (beyond the phone look) or
  stabilisation (except inside the TV-screen insert).
- It does not re-cut songs or invent captions: what the scenario owns goes back to `creative-director`, what the take
  owns goes back to `seedance-video`.
- Captions come from the scenario; the main road does not transcribe speech into subtitles.
- The TV-screen insert finds a bright, cool screen; a warm or dim screen, a screen never fully in frame, or a dark head
  in front of it are not handled.
- Lip-sync retiming cannot fix a closed mouth or lips stuck on a held vowel — that take is reshot.

## How it works

1. **Intake** — `ve intake <reel>/` reads both hand-offs, stops on any missing or unknown field, and writes the spec.
2. **Draft** — `ve render` (480×854), `ve check --sheet`, a look at the contact sheet, fixes by the FAIL rows.
3. **1080×1920** — `ve finish`, one encode, checked again into `final/reel.check.txt`.
4. **Post copy** — two captions and the first comment by the project's profile, facts checked.
5. **Hand-over** — `ve final` checks the folder and writes `about-reel.txt` and `plan-fields.json`.

## Files

```
SKILL.md                  the five-step road, the FAIL table, rare tasks (loaded when the skill triggers)
references/               hand-off fields, every check row and whose number it is, eye check, TV insert,
                          singer lip-sync, style cards, single edits
scripts/ve.py             intake, render, check, finish, final, view, cuts, beats, style
scripts/screen_fit.py     a clip fitted onto a TV screen in a room take (OpenCV)
scripts/style_card.py     a sample's editing style in numbers, and any file against it
scripts/retime_to_song.py, lipsync_check.py, av_check.py   singer lip-sync and sound-against-picture checks
scripts/test_*.py         offline tests on synthetic clips
assets/                   example post-copy profile for a fictional bakery
evals/                    test prompts and a small fixture reel (media made by ffmpeg)
```

Run the tests:

```bash
cd ~/.claude/skills/video-edit/scripts
uv run --no-project --python 3.12 --with pytest --with numpy --with scipy --with pillow --with librosa \
  --with opencv-python python -m pytest -q
```

## FAQ

**Does it work without the other two skills?** Yes for single edits, checks, cut counting, beat grids, the TV insert,
lip-sync and style cards. The full five-step road expects the two hand-off files they write.

**Can I edit footage from other AI video models or from my phone?** Yes: a take is any mp4. Write the spec yourself
(`references/operations.md`) or produce the hand-off files in the same format. The low-hum filter is set only for
Seedance takes, and takes from other models get the "phone" look by default.

**Why −14 LUFS?** It is our choice, not a platform rule: the hits we measured in our niche sat at −14, our early reels
at −17 to −20. The platform pages we cite give no loudness target. The script uses one constant gain so the level does
not pump inside the reel.

**What safe zone does it use for TikTok and Shorts?** Meta's Reels numbers (14 % top, 35 % bottom, 6 % sides) for
every reel. We did not check TikTok's or YouTube's own guidance, so treat those platforms as covered by the same
margins, not as verified.

**How does it keep captions off faces?** Apple Vision finds face rectangles on the clean picture twice a second; each
caption is drawn at the file's size and must not cross a face anywhere in its window. A top caption is placed 1 % of
the frame above the highest head top (the face box plus 45 % for hair).

**Does it generate subtitles from speech?** No. Captions and subtitles come from the scenario; karaoke lines use the
song's word timestamps (ElevenLabs Music word timestamps or a plain `[[start, end, word], …]` file, for example from
Whisper). Speech recognition is used only to measure style samples and in `av_check.py`.

**Does anything leave my machine?** No video, audio or text is uploaded. The network is used only to fetch packages
(uv), the Whisper model the first time `faster-whisper` runs, and a style sample with `yt-dlp` when you ask for one.

## License

MIT — see `LICENSE`. Issues and pull requests are welcome.
