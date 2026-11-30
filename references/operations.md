# A single edit without hand-offs from the two skills

The request is not "assemble the reel" but one edit of finished or someone else's material: trim, insert a piece, lay
a sound. There are no hand-off files, so step 1 is skipped: you write the spec `spec.json` yourself (the format is at
the top of `scripts/ve.py`), then as in step 2 — `ve render`, `ve check`. The take does not change, so any edit is
undone by editing a line of the spec; every version gets its own `out`.

| What | How in the spec |
|---|---|
| Trim | `picture: [{take, from, to}]`, `end` |
| Insert a piece in the middle | three pieces in a row: A up to the point, B, A from the same point |
| Reorder, replace a piece | the order and bounds of `picture` |
| Lay a sound or a voice | `sounds: [{file, at, from?, to?, gain_db?}]` |
| Replace the take's sound | `take_gain_db: -120` and `sounds` or `songs` |
| Change the song mid-reel | two entries in `songs`; `crossfade` softens the seam |
| Remove the take's hum or hiss | hum — `take_highpass_hz`: intake sets `TAKE_HIGHPASS` from `ve.py` under a Seedance take and 0 under another model's (by `spend_usd.model` of the hand-off); hiss — `take_denoise: true` |
| The picture is too clean, "plastic" | `look: "phone"` in the spec (intake sets it itself under a take not from Seedance): `ve finish` lays calm colour and grain on the picture under the captions, and softens a reel with no enlarged piece a little (`LOOKS` in `ve.py`). The draft does not change. Do not add sharpening on top: it cuts in wrinkles and freckles (in a side-by-side test the look without it was chosen) |
| Fade at the end | `fade_out` |

The picture takes the nearest whole frames, and the sound of a piece is placed exactly under its picture, so the
timeline is a sum of frames, not of seconds: count captions, lines and songs by the timeline (`ve view <reel> --spec
spec.json` shows the cuts). The script brings takes of different sizes and frame rates to one itself; the frame is cut
at the centre to 9:16.

What the spec cannot do, and why: speed changes (slowed-down people look unnatural — a speed key is refused),
transitions and picture overlays (cuts only), colour grading (except `look`) and stabilisation. Do not cut inside the
song here: `creative-director` cuts the song and puts the seam on the beat.

Without hand-off files the check rows that read them say SKIP. Captions still need the face detector (macOS, see
`SKILL.md`); a spec without captions does not.
