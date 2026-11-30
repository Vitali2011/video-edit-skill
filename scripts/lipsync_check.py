"""Lip-sync check of a sung take (video-edit references/singer-sync.md; the shoot — seedance-video, its file on a singer who sings your song): mouth opening per frame (MediaPipe Face Mesh, inner lips 13–14 / face height 10–152)
against vocal energy (Demucs vocal stem, RMS in frame-sized windows). Prints the best lag and correlation for each
vocal given, and writes a CSV per frame.

  uv run --no-project --python 3.11 --with "mediapipe==0.10.14" --with opencv-python --with "numpy<2" --with soundfile \
      python lipsync_check.py face.mp4 out.csv vocals_a.wav [vocals_b.wav …]

face.mp4 — the singer's face cropped and upscaled ×4 (a 480p face of ~25 px gives no landmarks otherwise):
  ffmpeg -i take.mp4 -vf "crop=W:H:X:Y,scale=4*W:4*H:flags=lanczos" -an -c:v libx264 -crf 12 face.mp4
MediaPipe 0.10.14 pinned: newer wheels dropped mp.solutions. Read the lag: minus = mouth earlier than the voice; the
target is 0 to −42 ms (mouth on the sound or one frame before; ITU-R BT.1359: sound early ≤ 45 ms). Correlation is low for
singing (held vowels keep the mouth open): compare with the same face against the model's own vocal — that is the ceiling
(coverband-g2-singer: 0.21 own, 0.18 ours before retime, 0.20 after).
"""
import csv, sys
import cv2, numpy as np, soundfile as sf, mediapipe as mp

video, out, vocals = sys.argv[1], sys.argv[2], sys.argv[3:]
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
opening = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        opening.append(np.nan)
        continue
    p = r.multi_face_landmarks[0].landmark
    d = lambda a, b: np.hypot(p[a].x - p[b].x, p[a].y - p[b].y)
    opening.append(d(13, 14) / max(d(10, 152), 1e-6))
mouth = np.array(opening)
n = len(mouth)
print(f"{video}: {n} frames at {fps:.0f} fps, face found in {np.sum(~np.isnan(mouth))}")


def energy(path):
    x, sr = sf.read(path)
    x = x.mean(axis=1) if x.ndim > 1 else x
    hop = sr / fps
    return np.array([np.sqrt(np.mean(x[int(i * hop):int((i + 1) * hop)] ** 2) + 1e-12) for i in range(n)])


def z(v):
    v = np.where(np.isnan(v), np.nanmean(v), v)
    return (v - v.mean()) / (v.std() + 1e-9)


rows = {"frame": range(n), "t": np.arange(n) / fps, "mouth": mouth}
for v in vocals:
    e = energy(v)
    rows[v] = e
    m, ez = z(mouth), z(20 * np.log10(e))
    best = max((float(np.mean(m[max(0, k):n + min(0, k)] * ez[max(0, -k):n - max(0, k)])), k) for k in range(-12, 13))
    print(f"  {v}: corr at 0 = {np.mean(m * ez):.2f}; best {best[0]:.2f} with mouth {best[1] / fps * 1000:+.0f} ms "
          f"relative to the voice (minus = mouth earlier)")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(rows.keys())
    for i in range(n):
        w.writerow([rows[k][i] if not isinstance(rows[k], range) else i for k in rows])
