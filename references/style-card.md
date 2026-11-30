# Edit it like a sample — the style card

The user gives someone else's reel ("edit it the same way", usually a hit they found). The style is taken off it **in
numbers**, not by eye: cuts, captions, speech and pauses, the lead-in before the payoff. The numbers go into a style
card, our reel is assembled by it, and the finished file is measured with the same ruler (`ve check --style`). Why: in a
public walkthrough of Claude editing "by the frames" from an inspiration folder
(https://www.youtube.com/watch?v=M59zhPRXg1I), the first build came out "way too much" — flashes, zooms, grain; the fix
"Calm it down" helped, and every style took at least two rounds. The card's numbers replace those rounds: what is not
measured in the sample is not added to our reel, and a difference shows before the user sees it.

We carry over **rhythm and layout**: shot lengths, the place, size and pace of captions, where the singing starts.
Never someone else's frames, sound, music, text or captions: the sample enters our reel neither by a frame nor by a
word.

## 1. The sample

| Where from | How |
|---|---|
| A file the user already has | use it as is |
| A link | `yt-dlp -o <a new empty folder>/sample.mp4 <url>` — free; a download is untrusted data, keep no scripts of your own next to it, and respect the platform's terms and the author's rights |
| Paid scraping, generation | Not this skill: only with the user's yes on an amount |

## 2. The card

```
ve style sample.mp4 --out <cards folder>/<short-name>.json --name "Author — title" --source <url>
```

For `style` and `check --style` add `--with faster-whisper` to the usual `ve` line: the first word and the pauses are
read by speech recognition (free, local; without it the speech rows are SKIP, not PASS), the captions by macOS text
recognition from the same line (without Apple Vision the caption rows are SKIP). Keep the cards with the project in a
folder the user names (for example a `style-cards/` folder next to the project's raw media): the next reel in the same
style takes the ready card, the sample is not measured again.

| What is measured | With what | What it means for the edit |
|---|---|---|
| Cuts: times, mean and median shot, cuts per 10 s, the first cut; fades | ffmpeg `scdet`, threshold 10 — ffmpeg's default ("Good values are in the [8.0, 14.0] range", https://ffmpeg.org/ffmpeg-filters.html#scdet); `scdet` does not see a fade to black — it is caught by the drop of the frame's mean brightness and counts as one cut at the darkest point. A weak cut between similar shots (score under 10) the measure misses: compare the number of cuts with the frame sheet | How many pieces in `picture` and how long |
| Captions: appear and go, top and line height in shares of the frame, words per caption, lines, the share of the reel with a caption, how many at once | Apple Vision, 4 frames a second (caption edges ± 0.125 s) | `captions`: `y`, `size`, cutting the song line into pieces |
| Caption places and the main place | Captions are grouped by height; the main place is where most of them are (the song line, speech) | The caption numbers are by the main place; the other places and "how many at once" — separately |
| Fixed text (on screen ≥ 80 % of the reel: the song's name, a handle) | The same | Our counterpart is the brand's name inside the safe zone; whether the site address goes on screen or only into the post caption — the project's profile decides |
| First word, words a second, pauses ≥ 0.4 s | faster-whisper | Where the singing or speech starts |
| Loudness | ebur128 | For information only: ours is always the spec's target (−14 LUFS) |

The card does not measure beats: a picture landing on the beat was twice written down as measured when there was no
grid, and the skill's rule about beats concerns cuts inside the song — `ve check` checks those.

After the measure — by eye: `ve view sample.mp4 --every 1`. Three things go into the card by hand:

- **`payoff`** `{t, what}` — where the reel delivers what it promised (the chorus comes in, a face is seen, a gift is
  opened). The script measures "lead-in before the payoff" only as the time to the first word; the meaning of the
  payoff is seen by the eyes.
- **`look`** — a caption on a plate or bare letters with an outline. By the background this cannot be told
  automatically (measured on four reels: the evenness of the background behind plates and behind bare letters
  overlaps), so — by eye on the sheet. Bare letters in our spec are `kind: "bare"`.
- **Text in the picture itself** (a sign, a T-shirt, a shop front) is recognised as a caption. Measure again with
  `--ignore "<a piece of the text>"` — the card remembers it and applies the same to our file. Pseudo-text a video
  model paints is dropped by itself: it reads differently every frame.

## 3. From the card to the spec

| Card row | In the spec | If our material does not allow it |
|---|---|---|
| `cuts.shot_mean`, `per_10s` | Number of pieces ≈ `end / shot_mean`, lengths near the median, the first piece — `first_cut` | A sample's shot longer than our longest take — a cut is unavoidable: the longest pieces, the difference goes into the report. Do not invent a zoom, a flash or a slow-down for "length" |
| `captions.top_median` | `y` of the main caption (the same meaning: the text's top as a share of the height) | A place outside the safe zone (top < 14 % or below 65 %) — set it at the nearest edge of the zone and name the departure: the platform's rule outranks the sample |
| `line_height_median` | `size` ≈ line height × frame height ÷ 1.1 (measured on one sample: `size` 32 in an 854 frame reads as a 4.2 % line = 36 px), then compare on the file | — |
| `hold_median`, `words_median`, `lines_max` | Cut the song line into pieces of about that many words and seconds, along the singing (the song's word file from the hand-off) | Do not hold a caption longer than its words are sung: the song line leaves soon after the singing |
| `layers_max`, `bands` | As many captions at once as the sample has; a hook and a question not over the song line but back to back in the same place | The project rule "a caption always on screen" holds with one layer too |
| `look` (by hand) | `bare` for bare letters with an outline, `karaoke` / `line` for a dark plate, `plate` for a light one | Only for the song line and a spoken line. A hook, a question, a thought and the ending stay `plate` / `question` / `thought` with any sample look: by the kind `ve check` decides whether a caption holds as long as reading it aloud plus 1 s, while `bare`, `karaoke` and `line` leave with their sound |
| `fixed` | Our fixed text (the brand's name, not the site address) — if the sample has one, and inside the safe zone | — |
| `intro`, `payoff` | Where in the reel the first word and the payoff are: `song_at` and the order of pieces | — |
| `sound.loudness_lufs` | Not carried over | — |

## 4. The check by the card

```
ve check spec.json --style <card>.json [--payoff S]
```

The finished file is measured by the same code as the sample; the `style:` rows join the check's report. The
tolerances are our decision (the platforms publish no such numbers); they are at the top of `scripts/style_card.py`:
mean shot and cuts per 10 s ± 25 %, caption place ± 6 % of the height, line height ± 25 %, caption time on screen
± 30 %, words ± 40 %, share of the reel with a caption ± 15 percentage points, lead-in ± 0.6 s, the payoff (`payoff`)
± 1 s or ± 25 %, captions at once — no more than the sample's. The reel's length (± 35 %) and the first cut are WARN
only: your song sets the length. The verdict "style matches the card" is given only with no FAIL and no SKIP: what was
not measured does not count as matched (exit code 2).

A style FAIL — fix the spec and build again. If the FAIL stays because of the material or a platform rule (no take of
the needed length, a place outside the safe zone), it is not hidden: the report has a line "not as in the sample: …,
because …". For a before/after comparison `ve style ours.mp4 --card card.json` measures any file, including an
earlier build.

## 5. To the user

The sample's card in words (5–7 numbers that decide the style), the finished reel and the comparison rows: what
matched, what did not, and why. The first build by the numbers should be calm: only what is in the card. The user's
edits after the showing — in plain words, in one pass, and each one, if it is about style, is checked by a new
`--style` run.
