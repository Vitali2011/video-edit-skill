# A singer's lips on our recording

Shooting the singer is `seedance-video`'s job (its file on a singer who sings yyour song, `references/singer.md`): the
model re-sings the input track, and the lips in the take follow **its** voice (in our first probe the mouth correlated
0.45 with the model's vocal and 0.14 with ours). The reel plays **our** recording, so the picture is fitted to it.
Everything is free and local.

| Step | Command | Why |
|---|---|---|
| 1. The voice without the music | `uv run --no-project --python 3.11 --with demucs --with "torchaudio<2.9" --with soundfile python -m demucs --two-stems=vocals -n htdemucs -o stems take.wav our_window.wav` | Compare a voice with a voice: the music throws the matching off |
| 2. Retime | `uv run --no-project --python 3.11 --with librosa --with opencv-python --with "numpy<2" --with soundfile python ${CLAUDE_SKILL_DIR}/scripts/retime_to_song.py take.mp4 model_vocals.wav our_vocals.wav our_mix.wav out.mp4 [--offset S]` | DTW between the model's voice and ours: for every moment of your song, the frame of the take where the model sang the same thing; speed kept within 0.8–1.25 |
| 3. Lip check | the face close up: `ffmpeg -i out.mp4 -vf "crop=W:H:X:Y,scale=4*W:4*H:flags=lanczos" -an -c:v libx264 -crf 12 face.mp4`, then `uv run --no-project --python 3.11 --with "mediapipe==0.10.14" --with opencv-python --with "numpy<2" --with soundfile python ${CLAUDE_SKILL_DIR}/scripts/lipsync_check.py face.mp4 out.csv our_vocals.wav` | Mouth opening per frame against the voice's energy: lag and correlation |
| 4. Shift | repeat step 2 with `--offset` | The target lag is 0…−42 ms (the mouth on the sound or one frame early): sound ahead of the lips is noticeable from 45 ms (ITU-R BT.1359) |
| 5. Sound against picture (optional) | `python3 ${CLAUDE_SKILL_DIR}/scripts/av_check.py reel.mp4 --song our_mix.wav --start <song second at video 0>` | A second-by-second table of loudness and sung words next to a frame sheet: which word sounds on which frame |

Correlation on singing is low (on a held vowel the mouth is open all the time) — compare with the same face against the
model's voice: that is the ceiling. **Not fixed** by retiming: the mouth is closed while the song sings; the lips sit
on a held vowel — reshoot or take another window of the song (the decision is the shooting skill's, verdict `rewrite`).

The retimed file is an input for `ve.py render` like an ordinary take (`picture`), the song is our recording in
`songs` with the same `song_at` as the window. The retimed file's sound is our recording too, not the model's hum, so
set `take_highpass_hz` in such a spec to 120 by hand, not to `TAKE_HIGHPASS` from `ve.py`, which intake sets: it cuts
the song's bass (a singer reel was built this way).

Step 3 pins MediaPipe 0.10.14: newer wheels dropped `mp.solutions`.
