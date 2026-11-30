#!/bin/sh
# Makes the two media files this test reel needs (media are not stored in the repo): a 10 s 480x854 take at 24 fps
# with a quiet room tone, and a 10 s "song" of tones. Free and local. Run it inside a copy of this folder.
set -e
ffmpeg -v error -y -f lavfi -i "testsrc2=size=480x854:rate=24:duration=10" \
  -f lavfi -i "anoisesrc=color=pink:amplitude=0.01:duration=10:sample_rate=48000" \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest take.mp4
ffmpeg -v error -y -f lavfi -i "sine=frequency=220:duration=10:sample_rate=48000" \
  -f lavfi -i "sine=frequency=330:duration=10:sample_rate=48000" \
  -filter_complex "[0][1]amix=inputs=2,volume=4,tremolo=f=2:d=0.6[a]" -map "[a]" song-cut.wav
echo "take.mp4 and song-cut.wav written"
