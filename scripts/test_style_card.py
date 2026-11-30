#!/usr/bin/env python3
"""style_card.py on synthetic clips: cuts where we put them, captions tracked through OCR jitter, a fixed credit kept apart,
the comparison passing a card against itself and failing what differs — no network, nothing paid.

  cd skills/video-edit/scripts && python3 -m pytest test_style_card.py -q
Needs ffmpeg and numpy; the rendered-caption test also needs Apple Vision (pyobjc-framework-Vision) and is skipped
without it.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_card as sc  # noqa: E402


def clip(path, colours=("red", "blue", "green"), secs=(1.0, 1.5, 1.5)):
    """Pieces of solid colour back to back: hard cuts at the sums of `secs`, with a tone under them."""
    ins, parts = [], []
    for i, (c, s) in enumerate(zip(colours, secs)):
        ins += ["-f", "lavfi", "-i", f"color=c={c}:size=480x854:rate=24:duration={s}"]
        parts.append(f"[{i}:v]")
    n = len(colours)
    ins += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={sum(secs)}"]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *ins,
            "-filter_complex",
            "".join(parts) + f"concat=n={n}:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            f"{n}:a",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


def frames(seq, fps=4):
    """[(t, boxes)] from [(seconds, [(text, top)])]: what OCR would give, one entry per frame."""
    out, t = [], 0.0
    for secs, boxes in seq:
        for _ in range(int(secs * fps)):
            out.append(
                (
                    round(t + 0.5 / fps, 3),
                    [(txt, top, 0.035, 0.2, 0.6) for txt, top in boxes],
                )
            )
            t += 1 / fps
    return out


def card(**over):
    c = {
        "name": "sample",
        "length": 30.0,
        "cuts": {
            "count": 9,
            "per_10s": 3.0,
            "shot_mean": 3.0,
            "first_cut": 2.0,
            "times": [],
        },
        "captions": {
            "count": 8,
            "top_median": 0.5,
            "line_height_median": 0.035,
            "hold_median": 3.5,
            "words_median": 6,
            "cover": 1.0,
            "lines_max": 1,
            "layers_max": 1,
            "bands": [],
            "fixed": [],
            "items": [],
        },
        "sound": {"word_count": 50, "loudness_lufs": -9.0},
        "intro": 0.0,
        "payoff": None,
    }
    for k, v in over.items():
        c[k] = v
    return c


class Cuts(unittest.TestCase):
    def test_cuts_are_found_where_the_pieces_meet(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "c.mp4")
            clip(p)
            t, fades = sc.cuts(p)
            self.assertEqual(fades, [])
            self.assertEqual(len(t), 2, t)
            self.assertAlmostEqual(t[0], 1.0, delta=0.05)
            self.assertAlmostEqual(t[1], 2.5, delta=0.05)
            s = sc.shot_stats(t, 4.0)
            self.assertEqual(s["count"], 2)
            self.assertAlmostEqual(s["shot_mean"], 4.0 / 3, delta=0.05)
            self.assertAlmostEqual(s["first_cut"], 1.0, delta=0.05)
        finally:
            shutil.rmtree(d, True)

    def test_a_fade_to_black_is_one_cut_and_a_hard_cut_to_black_is_not_a_fade(self):
        ramp = [
            (i / 30, 144 - i * 16) for i in range(9)
        ]  # 144 → 16 over 8 frames: the sample's fade at 6 s
        series = (
            [(-1 + i / 30, 144) for i in range(30)]
            + ramp
            + [(0.3 + i / 30, 27) for i in range(30)]
        )
        ((start, darkest),) = sc.dips(series)
        self.assertAlmostEqual(darkest, 0.27, delta=0.02)
        self.assertLess(start, 0.1)
        hard = [(i / 30, 144) for i in range(30)] + [
            (1 + i / 30, 18) for i in range(30)
        ]
        self.assertEqual(sc.dips(hard), [])

    def test_one_shot_has_its_length_as_the_shot(self):
        s = sc.shot_stats([], 29.65)
        self.assertEqual((s["count"], s["shot_mean"], s["first_cut"]), (0, 29.65, None))


class Captions(unittest.TestCase):
    def test_ocr_jitter_is_one_caption_and_a_credit_is_kept_apart(self):
        credit = ('"Mama" by Noah', 0.8)
        f = frames(
            [
                (2.0, [("Mama, I still call your name", 0.5), credit]),
                (
                    1.0,
                    [("Mama, I stil call your narne", 0.5), credit],
                ),  # OCR flips letters
                (3.0, [("When the night comes down", 0.48), credit]),
            ]
        )
        caps, fixed = sc.track_captions(f, 6.0)
        self.assertEqual([c["text"] for c in caps][1:], ["When the night comes down"])
        self.assertEqual(len(caps), 2)
        self.assertAlmostEqual(caps[0]["end"], 3.0, delta=0.13)
        self.assertEqual(len(fixed), 1)
        self.assertIn("Noah", fixed[0]["text"])

    def test_a_frame_without_a_read_does_not_split_a_caption(self):
        seq = [
            (2.0, [("Maa Kay bina kaise", 0.1), ("Satyaswami", 0.92)]),
            (0.25, [("Satyaswami", 0.92)]),
            (2.0, [("Maa Kay bina kaise", 0.1), ("Satyaswami", 0.92)]),
            (0.5, [("Satyaswami", 0.92)]),
            (2.0, [("Me: ese", 0.18), ("atyaswami", 0.92)]),
        ]
        caps, fixed = sc.track_captions(frames(seq), 6.75)
        self.assertEqual([c["text"] for c in caps], ["Maa Kay bina kaise", "Me: ese"])
        self.assertEqual([f["text"] for f in fixed], ["Satyaswami"])

    def test_a_handle_read_with_long_breaks_is_still_fixed_text(self):
        h = ("Satyaswami", 0.92)
        seq = [
            (3.0, [("Maa Kay bina kaise", 0.1), h]),
            (1.5, [("Maa Kay bina kaise", 0.1)]),
            (1.5, [("Me: ese", 0.18), h]),
            (4.0, [("Me: ese", 0.18), h]),
        ]
        caps, fixed = sc.track_captions(frames(seq), 10.0)
        self.assertEqual([f["text"] for f in fixed], ["Satyaswami"])
        self.assertEqual(sc.layers_max(caps), 1)

    def test_same_words_in_another_place_are_another_caption(self):
        f = frames(
            [
                (
                    2.0,
                    [
                        ("Mama, I still call your name", 0.5),
                        ('"Mama, I still call your name" by Noah', 0.8),
                    ],
                )
            ]
        )
        caps, fixed = sc.track_captions(f, 10.0)
        self.assertEqual((len(caps), len(fixed)), (2, 0))

    def test_a_misread_flash_is_not_a_caption(self):
        f = frames([(0.25, [("xq", 0.3)]), (2.0, [("Real words here", 0.5)])])
        caps, _ = sc.track_captions(f, 10.0)
        self.assertEqual([c["text"] for c in caps], ["Real words here"])

    def test_two_stacked_lines_are_one_caption(self):
        f = frames(
            [(2.0, [("so sick and tired of hearing", 0.70), ("I've had enough", 0.74)])]
        )
        caps, _ = sc.track_captions(f, 10.0)
        self.assertEqual(len(caps), 1)
        self.assertEqual(caps[0]["lines"], 2)

    def test_text_painted_into_the_picture_is_not_a_caption(self):
        junk = [
            "THESY SOLI FESSICTAL",
            "THESY 50U FESVICTAL",
            "Cod THESY SOR FESSICAL",
            "THESY SOLT FRESICTRI",
        ]
        seq = [(0.25, [("Grandma Anna,", 0.56), (j, 0.93)]) for j in junk * 3]
        caps, _ = sc.track_captions(frames(seq), 10.0)
        self.assertEqual([c["text"] for c in caps], ["Grandma Anna,"])

    def test_a_note_sign_is_not_a_word(self):
        caps, _ = sc.track_captions(frames([(2.0, [("J Grandma Anna,", 0.56)])]), 10.0)
        self.assertEqual(caps[0]["words"], 2)

    def test_the_main_place_is_the_one_with_most_captions_and_layers_are_counted(self):
        lyric = [
            (1.0, [(w, 0.56), ("Everyone knew it", 0.04)])
            for w in ("Grandma Anna", "up at dawn", "pies go in", "that look")
        ]
        caps, fixed = sc.track_captions(
            frames(lyric + [(4.0, [("other words", 0.56)])]), 8.0
        )
        s = sc.caption_stats(caps, fixed, 8.0)
        self.assertAlmostEqual(s["top_median"], 0.56, delta=0.01)
        self.assertEqual(s["count"], 5)
        self.assertEqual(s["layers_max"], 2)
        self.assertEqual(len(s["bands"]), 2)


class Compare(unittest.TestCase):
    def test_a_card_matches_itself(self):
        rows = sc.compare(card(), card())
        status = {r[1]: r[0] for r in rows}
        for name in (
            "mean shot",
            "cuts per 10 s",
            "caption place",
            "caption size (line height)",
            "caption time on screen",
            "words per caption",
            "caption on screen",
            "captions at once",
            "intro before the first word",
        ):
            self.assertEqual(status.get(name), "PASS", (name, rows))
        self.assertEqual(sc.verdict(rows), ("style matches the card", 0))

    def test_choppier_cuts_fail(self):
        ours = card()
        ours["cuts"] = dict(ours["cuts"], shot_mean=1.5, per_10s=6.0)
        fails = {r[1] for r in sc.compare(ours, card()) if r[0] == "FAIL"}
        self.assertTrue({"mean shot", "cuts per 10 s"} <= fails, fails)

    def test_captions_in_another_place_and_rhythm_fail(self):
        ours = card()
        ours["captions"] = dict(
            ours["captions"], top_median=0.35, hold_median=2.0, words_median=3
        )
        fails = {r[1] for r in sc.compare(ours, card()) if r[0] == "FAIL"}
        self.assertTrue(
            {"caption place", "caption time on screen", "words per caption"} <= fails,
            fails,
        )

    def test_two_captions_at_once_fail_against_one(self):
        ours = card()
        ours["captions"] = dict(ours["captions"], layers_max=2)
        self.assertIn(
            ("FAIL", "captions at once"),
            [(r[0], r[1]) for r in sc.compare(ours, card())],
        )

    def test_unmeasured_captions_are_skip_never_pass(self):
        ours = card(captions="SKIP: pyobjc-framework-Vision not installed")
        rows = sc.compare(ours, card())
        self.assertIn(("SKIP", "captions"), [(r[0], r[1]) for r in rows])
        line, code = sc.verdict(rows)
        self.assertNotEqual(code, 0)
        self.assertIn("SKIP", line)
        self.assertFalse(
            [r for r in rows if r[1].startswith("caption") and r[0] == "PASS"]
        )

    def test_words_not_measured_are_skip_and_no_words_is_a_measurement(self):
        rows = sc.compare(
            card(sound={"words": "SKIP: faster-whisper not installed"}), card()
        )
        self.assertIn(
            ("SKIP", "intro before the first word"), [(r[0], r[1]) for r in rows]
        )
        quiet = dict(intro=None, sound={"word_count": 0})
        self.assertIn(
            ("PASS", "intro before the first word"),
            [(r[0], r[1]) for r in sc.compare(card(**quiet), card(**quiet))],
        )
        self.assertIn(
            ("FAIL", "intro before the first word"),
            [(r[0], r[1]) for r in sc.compare(card(**quiet), card())],
        )

    def test_a_payoff_written_as_a_bare_second_works(self):
        rows = sc.compare(card(payoff={"t": 9.0, "what": "x"}), card(payoff=2.0))
        self.assertIn(("FAIL", "payoff"), [(r[0], r[1]) for r in rows])

    def test_a_payoff_in_the_card_without_ours_is_skip(self):
        theirs = card(payoff={"t": 2.0, "what": "chorus"})
        self.assertIn(
            ("SKIP", "payoff"), [(r[0], r[1]) for r in sc.compare(card(), theirs)]
        )

    def test_loudness_is_reported_not_copied(self):
        ours = card(sound={"word_count": 50, "loudness_lufs": -14.0})
        row = [r for r in sc.compare(ours, card()) if r[1] == "loudness"][0]
        self.assertEqual(row[0], "INFO")

    def test_a_late_payoff_fails_when_both_have_one(self):
        ours = card(payoff={"t": 9.0, "what": "chorus"})
        theirs = card(payoff={"t": 2.0, "what": "chorus"})
        self.assertIn(
            ("FAIL", "payoff"), [(r[0], r[1]) for r in sc.compare(ours, theirs)]
        )


class Rendered(unittest.TestCase):
    """Captions drawn by ve.py, read back by Apple Vision: the place and timing the spec asked for."""

    @unittest.skipUnless(sys.platform == "darwin", "Apple Vision")
    def test_rendered_captions_are_read_back(self):
        try:
            import Vision  # noqa: F401
        except ImportError:
            self.skipTest("pyobjc-framework-Vision not installed")
        import ve

        d = tempfile.mkdtemp()
        try:
            clip(os.path.join(d, "t.mp4"), ("gray", "navy"), (2.0, 2.0))
            spec = {
                "size": [480, 854],
                "fps": 24,
                "end": 4.0,
                "out": "o.mp4",
                "picture": [{"take": "t.mp4", "from": 0, "to": 4.0}],
                "captions": [
                    {
                        "t": 0.0,
                        "end": 2.0,
                        "text": "First line here",
                        "kind": "karaoke",
                        "y": 0.5,
                    },
                    {
                        "t": 2.0,
                        "end": 4.0,
                        "text": "Second line now",
                        "kind": "karaoke",
                        "y": 0.5,
                    },
                ],
            }
            p = os.path.join(d, "s.json")
            json.dump(spec, open(p, "w"))
            try:
                ve.main(["render", p])
            except SystemExit as e:
                self.assertFalse(e.code)
            c = sc.measure(os.path.join(d, "o.mp4"))
            caps = c["captions"]["items"]
            self.assertEqual(
                [x["text"] for x in caps], ["First line here", "Second line now"]
            )
            self.assertAlmostEqual(caps[1]["t"], 2.0, delta=0.15)
            self.assertAlmostEqual(c["captions"]["top_median"], 0.5, delta=0.03)
            self.assertEqual(c["cuts"]["count"], 1)
        finally:
            shutil.rmtree(d, True)


if __name__ == "__main__":
    unittest.main()
