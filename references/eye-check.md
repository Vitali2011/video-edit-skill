# The frame sheet — a look before the draft goes to the user

The model does not watch video: it sees frames. The script has already measured the sound, the safe zone and the
faces; what is left for the eye is what a number does not catch.

**What to open.** `ve check … --sheet` puts one sheet `<draft>.ve-sheet.jpg` next to the draft (a long reel gets pages
`-1`, `-2`): the first and last frame, a frame a second, both sides of every cut, and every frame where the check
found a caption on a face.

| Look at | Not good if | What to do |
|---|---|---|
| Every caption on its frame | the letters merge with the picture; the caption covers a hat or the object the frame is about (faces the script checked itself, hats and objects it did not; intake says which caption it left on a head top) | move it: `y`, and `x` for a thought; cut a long one |
| The first and last frame | a black or empty frame; the last frame is in the middle of a movement that breaks off | move `end` or the start of a piece in `picture` |
| Both sides of a cut, if there are several pieces | a person or an object jumps between neighbouring frames | move the piece's boundary |
| The frame where the song comes in, if it is switched on in frame | the finger has not touched yet: the song comes in no earlier than the touch | `seedance-video` (`keep`) or `creative-director` (the song's second) |

A detail too small to see — take a bigger frame: `ve view <draft> --every 0 --at <second> --width 480`; a face or hands —
`--from S --to S --every 0.2 --crop x0,y0,x1,y1` (shares of the frame).
