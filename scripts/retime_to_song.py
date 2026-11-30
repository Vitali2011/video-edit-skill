"""Retime a sung take so the singer's lips land on OUR song, not on the model's re-sung vocal
(video-edit references/singer-sync.md; the shoot — seedance-video, its file on a singer who sings your song).

The lips in a Seedance take follow the model's own vocal (probe 1: mouth vs its vocal 0.45, vs ours 0.14). So:
DTW between the model's vocal stem and ours (MFCC 20 + deltas, 10 ms) → for every moment of our song, the moment of the
take where the model sang the same thing → smoothed, monotonic, speed kept within 0.8–1.25 → each output frame is the take's
frame at that moment (the nearest one; at 24 fps a frame is 42 ms). Our song is muxed on top.

  uv run --no-project --python 3.11 --with librosa --with opencv-python --with "numpy<2" --with soundfile \
      python retime_to_song.py take.mp4 model_vocals.wav our_vocals.wav our_mix.wav out.mp4 [--offset SEC]

model_vocals / our_vocals — Demucs vocal stems of the take's own sound and of our song's window (same length):
  uv run --no-project --python 3.11 --with demucs --with "torchaudio<2.9" --with soundfile \
      python -m demucs --two-stems=vocals -n htdemucs -o stems take.wav our_window.wav
--offset: a constant shift added after the map (plus = picture later), for a final nudge by the mouth check
(lipsync_check.py): coverband-g2-singer needed −0.08 to bring the lag from +83 ms to 0.
Prints the map at every half second so a person can read what moved where.
"""
import argparse, subprocess, tempfile, os
import cv2, librosa, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("take"); ap.add_argument("model_vocals"); ap.add_argument("our_vocals"); ap.add_argument("our_mix")
ap.add_argument("out"); ap.add_argument("--offset", type=float, default=0.0)
a = ap.parse_args()

SR, HOP = 16000, 160
def feat(path):
    y, _ = librosa.load(path, sr=SR)
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=HOP)
    return np.vstack([m, librosa.feature.delta(m)])

M, O = feat(a.model_vocals), feat(a.our_vocals)
_, wp = librosa.sequence.dtw(X=O, Y=M, metric="cosine")
wp = wp[::-1]
ours_t = np.arange(O.shape[1]) * HOP / SR
model_t = np.zeros_like(ours_t)
for i in range(O.shape[1]):
    js = wp[wp[:, 0] == i, 1]
    model_t[i] = np.median(js) * HOP / SR if len(js) else np.nan
model_t = np.interp(ours_t, ours_t[~np.isnan(model_t)], model_t[~np.isnan(model_t)])
# smooth over ~0.3 s, then keep it monotonic with the speed between 0.8 and 1.25
k = 31
model_t = np.convolve(np.pad(model_t, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
dt = HOP / SR
for i in range(1, len(model_t)):
    step = model_t[i] - model_t[i - 1]
    model_t[i] = model_t[i - 1] + min(max(step, 0.8 * dt), 1.25 * dt)
for t in np.arange(0, ours_t[-1], 0.5):
    print(f"song {t:5.2f} s → take {np.interp(t, ours_t, model_t):5.2f} s  ({np.interp(t, ours_t, model_t) - t:+.2f})")

cap = cv2.VideoCapture(a.take)
fps = cap.get(cv2.CAP_PROP_FPS)
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
h, w = frames[0].shape[:2]
n_out = int(min(len(frames) / fps, ours_t[-1]) * fps)
tmp = tempfile.mkdtemp()
vw = cv2.VideoWriter(os.path.join(tmp, "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for k_ in range(n_out):
    src = np.interp(k_ / fps, ours_t, model_t) - a.offset
    vw.write(frames[int(np.clip(round(src * fps), 0, len(frames) - 1))])
vw.release()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(tmp, "v.mp4"), "-i", a.our_mix, "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", a.out],
               check=True)
print(f"{a.out}: {n_out} frames at {fps:.0f} fps, our song on top")
