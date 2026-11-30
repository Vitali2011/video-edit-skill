# A reel with a cartoon on the TV

A filmed room with an empty glowing screen, and a cartoon plays on the screen. The road is the same — the five steps of
`SKILL.md`; below is only what differs for this reel. The insert is made by `scripts/screen_fit.py`, called by
`ve finish`. Everything is local. The room take itself is shot by `seedance-video` (its file on a cartoon on a TV,
`references/cartoon.md`).

| Step | What is different |
|---|---|
| 1. Intake | `handoff-sv.json` has two files: the room take and `cartoon` — an mp4 of the cartoon with sound, longer than the reel. There may be no song. `ve intake` puts `screen` and the cartoon's sound as `steady` into the spec itself |
| 2. Draft | In the spec: `screen: {cartoon, offset, ignore, stabilize?, stroke?}` and `sounds: [{file: <the cartoon's sound>, at: 0, from: <offset>, steady: true}]`. Take the cartoon's sound already levelled, without sharp peaks (as in our first such reel: −25.7 LUFS with a −13 dBFS peak), not the raw sound of `cartoon.mp4` (−27.3 LUFS with a −2.7 dBFS peak): the shared gain lifts the quiet raw sound, its peaks hit the limiter, and the row "screen sound steady" fails. The cartoon's second on frame 0 is `screen.offset`, and the sound plays the same second (the check compares this by sound): if the sound file runs from the cartoon's second zero, `from` = `offset`. `ignore` is a box `[x0, y0, x1, y1]` in shares of the frame where people move; if someone moves in frame it is required (find it with `ve view <take> --every 1`). `stabilize: true` — if the whole camera shakes. Fuss and steps — `take_quiet`, the take's hiss — `take_denoise: true`. The draft goes without the cartoon on the screen (the insert is made at 1080), but with its sound |
| 3. 1080 | `ve finish` does, in order: clean picture → 1080 → cartoon onto the screen → after `stabilize` a sharpness pass → the `look` and captions → check. Intermediate files go to `finish/` next to the spec; `final/` gets only the reel and its check. The screen is looked at already at 1080 (table below) |

The order is kept by `ve finish`, not by your own script: `screen_fit.py` keeps the sound of the first file it is given,
so the room with the cartoon's sound is assembled before the insert, and the captions after it; another order lost the
sound or the captions.

## The screen's sound

A cartoon on the TV is a sound the viewer sees playing, so its level never changes for a moment: a TV dipped under a
line or interrupted, the viewer hears at once. The script holds this itself — one gain over the whole reel, each track
with its own peak limiter. A child's line it puts within the row "line against the screen's speech" (table below) with
a 3 dB margin: a shout goes down, a whisper goes up. Do not cut a wrong word in the cartoon out of the sound — the
phrase will break off; give the right word as a caption.

Rows `ve check` adds to such a reel (thresholds are our estimate from one accepted reel and three rejected ones):

| What is measured | Norm |
|---|---|
| The screen sound's level in every 0.5 s window of the finished file | within ±1.5 dB of its usual level; a sound that ends before the reel — a refusal |
| A line against the screen's speech | from −10 to +6 dB: above — "shouts over the TV" (FAIL), below — WARN |
| The take's noise outside lines against the screen's speech | not louder than the screen's speech (FAIL), louder than −10 dB — WARN; fixed with `take_quiet` |
| The cartoon's sound against its picture | the cartoon's second on frame 0 by sound matches `screen.offset` |

A line still cannot be made out over the cartoon — shift the cartoon (`screen.offset` and the sound's `from` by the same
number of seconds) so the line falls on a quiet place, or give it as a caption `kind: line` over its whole window.

## What to look at in 1080

| Look at | Not good if |
|---|---|
| The screen's edge (`ve view reel.mp4 --every 0.5 --crop <the screen's box> --width 480`) | a torn fringe or specks; a frame of its own over the TV's frame; the insert's corner slides off the screen's corner |
| Shake | the insert trembles against the TV's frame. After `stabilize` judge the room by a separate motion measure, not by `screen_fit.py`'s own number: the tool that made the fix does not see its own error |
| People in front of the screen | a head or a hand that came onto the screen is cut off or has a torn edge |

## What not to do, and the limits

- Do not track the insert by the motion of the whole frame: people pull the tracking, the insert jumps. The screen's own
  edge leads; `ignore` covers the people.
- Do not extend a screen edge that left the frame by the glow up to the frame's edge: the insert stretches and trembles.
  The script leads such corners as a rigid frame from a frame where the whole screen is visible, and prints in how many
  frames that happened.
- Do not replace only the glowing pixels on the screen: a fringe stays along the edge. The picture goes over the whole
  screen inside the TV's real frame; do not draw a frame of your own.
- Do not put a compressor, `loudnorm` or a shared limiter on the whole mix: they follow the shouting, and the TV sags.
- The glow is looked for as bright and not warm: a warm or dim screen is not found. The cut-out of what enters the
  screen from below is tuned to a light object; a dark head is not tested.
- `stabilize` stops if the frames match poorly (check `ignore`) or the edges need a zoom of more than 20 %; a slow
  residue of motion stays — do not promise a tripod.
- No frame shows the whole screen — the script stops: another take is needed.
