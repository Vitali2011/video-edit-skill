# Hand-off files — what step 1 reads

Two JSON files in the reel folder `<reel>/`; the paths in them are relative to that folder. `ve intake <reel>/` checks
both and writes the spec draft `<reel>/edit/spec.json`. A required field missing, or a field the script does not know —
it names the skill and the field and stops: a field lost in silence is found only in the finished reel. It stops the
same way on a line over sung words, a line with no voice in the take or quieter than the music, an opening line later
than 3 s, captions with a hole, three at once or faster than reading, and an ending without whom to send it to
(`SKILL.md`, step 1). The names and fields are shared by the three skills; a field changes in all three at once.

The spec remembers what it was made from (`_handoff.sha256`): the captions, the opening line and the hero's line, the
song with its entry second and its word file, the take and its seconds `keep`, `opening_in_take`, `line_in_take`, the
cartoon — and the files of the song, words, take and cartoon themselves, because a re-cut of the song rewrites them in
place. The post brief, spend, opening type, shots, the take's cuts, the gate report, the prompt and the scenario do not
count. A repeated `ve intake` with the same hand-off leaves the spec as it is, with the edits of step 2. The hand-off
changed — the old spec is renamed to `spec.old-N.json`, a new one is written, and the script prints how the old one
differs from the new one and which fields of the old one were set by hand; it does not carry hand edits over: an edit
made for the old seconds may not fit the new ones. `ve check` and `ve finish` give a FAIL if the hand-off files are
there but the mark is not, or the hand-off changed after intake: "`ve intake` again". Without hand-off files (a single
edit, `operations.md`) the row is SKIP.

The lines' seconds are not written into the spec: `ve render` and `ve check` take them every time from
`opening_in_take` and `line_in_take`, mapped through `keep` into reel seconds. A spec where a scenario line has other
seconds (by more than 0.05 s) gets a FAIL: the take's hand-off owns those seconds. The script judges a line against the
song by one rule at intake and in the check: sung words under its seconds (`words.json`); `line.gap` stops nothing.

## `handoff-cd.json` — from creative-director

| Field | What |
|---|---|
| `scenario` | the second-by-second scenario file |
| `hook_code` | the opening-type code from the catalogue `${CLAUDE_SKILL_DIR}/../creative-director/references/hooks.md` (A1–E2, S1 — the song first). Required; the edit writes it into `about-reel.txt` and `plan-fields.json` at hand-over |
| `opening` | `{who, text, end}`: the opening line — who speaks, the words, and `end`, the second the song comes in, no later than 3.5: the line's end, and with a touch (`song.cue`) — later than the voice's end; or `null`: the song opens the reel, and `song.enters_at` no later than 0.5 (which opening — the project profile decides). Required, except for a room take under a cartoon on the TV (`handoff-sv.json` has `cartoon`): there the sound is the cartoon's. Where the voice sounds in the take — `opening_in_take`; intake and the check compare both ends: `song.enters_at` (one second for the song, not moved in the spec) — within 0.5 s after the end of the voice in the take (with `song.cue` — 1.5 s), else FAIL |
| `shots` | `[{t, end, size, angle, move, event}]`: the reel's shots (how many — a rule of the project profile), each with `t` and `end` in seconds. The edit compares their number with the cuts of the finished file (row `shots as the scenario plans`, `final-check.md`); `plan-fields.json` gets the finished reel's shot count by the cut counter, the scenario's number goes next to it in `about-reel.txt` if it differs |
| `song` | `{file, words, song_at, enters_at, cue, level}`: the song, already cut for the reel, plays from its start (`song_at` = 0) and comes into the reel at second `enters_at` — equal to `opening.end`; `cue` — an optional reel second where a phone or a knob is touched in frame: the song comes in 0.5–1 s after it, else an intake FAIL; `words` — the sung words in this song's seconds (in the reel they sound `enters_at` later): ElevenLabs Music word timestamps or a plain `[[start, end, word], …]` file (for example from Whisper) both work. The edit does not re-cut the song. The song plays to the end of the reel — row `the song plays to the end` (`final-check.md`). `level` — an optional level over the reel, `[[reel second, dB], …]`: seconds strictly rising, the level in a straight line between points, each ≤ 0 (0 — as cut) and no lower than the one before — a volume knob in frame is turned up, quieter before it. The scenario owns it: the edit reads it from here at every build and check, does not write it into the spec and does not take it into the intake mark (an edit of the level alone does not reset the spec's edits); the spec's song must be the `file` from here, else the level would be lost — FAIL. At the entry the song with it must be heard over the take's sound as the build lays it (`take_quiet`, hum cut, the line's lift). Points before the entry followed by another point before the entry do nothing — WARN. A reel with a cartoon on the TV may have no song |
| `line` | `{who, text, gap: [t0, t1]}`: an optional hero's line and the pause in the song it is meant for, in reel seconds. A reel without one — no field or `null`, and then no `line_in_take` either |
| `captions` | `[{t, end, text, kind}]` in reel seconds. `kind`: `hook`, `thought` ("\*words\* emoji"), `lyric`, `line`, `question`; intake maps them to the spec kinds `plate`, `thought`, `karaoke`, `line`, `question`. The caption's place (`where`) may be left out and is not used: the edit sets a top caption itself by the faces in the take — just above the heads, and with no room there, under the face. Every line — the opening and the hero's — has its own subtitle: a `line` caption over its seconds with its words, else a FAIL at intake and in the check |
| `post` | `{brief, send_call}`: who the post is for and one real detail of the song; `send_call` — the whole ending phrase, the same words as on the last plate ("Send this to your sister."), starting with "Send this to"; whom to — the scenario picks by the project profile's rule; `null` — no call plate (a reel about a loss). A plate at the end of the captions must hold these words, else intake and the check FAIL |
| `take_seconds` | the take's length for `seedance-video`; the edit does not read it |
| `spend_usd` | the scenario's spend by key (`lyrics`, `music`, `first_frame` — the first-frame photo…) and the names of the logs; the edit prints them at hand-over, each under its own key |

## `handoff-sv.json` — from seedance-video

| Field | What |
|---|---|
| `take` | an untouched copy of the take; the edit writes nothing next to it. The spec's frame rate is its own if it is a whole 24, 25 or 30 (Seedance gives 24, some other models 25), else 24: the build resamples the take to the spec's rate, and 24 under a 25-fps take dropped a frame every second |
| `verdict` | `keep` or `post`; with another verdict the take is not assembled |
| `keep` | `[[from, to], …]` — the take's seconds that go into the reel, in order |
| `gates` | the take's gate report; the edit does not repeat them |
| `prompt` | the take's prompt |
| `opening_in_take` | `{t, end, how}` — the take's seconds where the opening line sounds, the same way as `line_in_take`. Required if the scenario has an opening line. In reel seconds the voice must start before 3 s |
| `line_in_take` | `{t, end, how}` — the take's seconds where the hero's line sounds. `how: measured` — `sv handoff` found the voice in the take's sound under the lips the judge saw; `how: manual` — seconds set in the session, `sv handoff … --line-at T0-T1`. The planned seconds of the job (`--line`) do not go here: the model puts the line elsewhere. Without `how` intake refuses: "run `sv handoff` again". Required if the scenario has a line |
| `cuts_in_take` | `[t, …]` — the seconds of cuts inside the take, found in the frame review. Optional; the edit maps them through `keep` into reel seconds and prints them next to the cuts found in the finished file; a cut from here the finished file's detector did not name it looks for near its second at half the threshold and counts (`final-check.md`, row `shots as the scenario plans`). Changed after intake — the check FAILs, a repeated `ve intake` keeps the spec and updates the cuts |
| `cartoon` | the cartoon for the TV screen — only in such reels |
| `spend_usd` | the spend on the take, the approval's name, `model` — which model was paid for, `takes_before` — earlier paid attempts of the same job. By `model` the edit labels the spend in `about-reel.txt` and sets the hum filter: `take_highpass_hz` 300 only under a Seedance take, without `model` — as for Seedance. Takes of other jobs (a comparison on another model) do not count — that is their spend log's business |
