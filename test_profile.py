"""Check the public profile assets and the audio experiment offline."""

import re
import struct
import unittest
import wave
from xml.etree import ElementTree as ET

import odd_hit


class ProfileTests(unittest.TestCase):
    def test_links_and_images(self):
        for page in ("README.md", "experiment.md", "notes.md"):
            text = (odd_hit.HERE / page).read_text(encoding="utf-8")
            for link in re.findall(r'(?:href="|src="|\]\()([^")]+)', text):
                if link == "https://colab.research.google.com/github/tensor0x/tensor0x/blob/main/lab.ipynb":
                    link = "./lab.ipynb"
                path = re.sub(r"^https://raw\.githubusercontent\.com/tensor0x/tensor0x/(?:main|[a-f0-9]{40})/", "", link.split("?")[0])
                self.assertTrue((odd_hit.HERE / path).is_file(), link)

        for name in odd_hit.HERE.glob("*.svg"):
            svg = ET.parse(name).getroot()
            self.assertIn("viewBox", svg.attrib)
            self.assertTrue(svg.findtext("{*}title"))
            for node in svg.iter():
                self.assertNotIn(node.tag.split("}")[-1], {"script", "foreignObject"})
                for key, value in node.items():
                    if key.endswith("href"):
                        self.assertTrue(value.startswith(("#", "data:image/jpeg;base64,", "data:image/png;base64,")))

    def test_recording_and_marker(self):
        samples, scores = odd_hit.experiment()
        step = scores.index(max(scores)) + 1
        self.assertEqual(step, odd_hit.REPLACEMENT)
        self.assertEqual(len(scores), 32)
        svg = ET.parse(odd_hit.HERE / "waveform.svg")
        self.assertIn(f"Step {step} ", svg.findtext("{*}desc"))
        with wave.open(str(odd_hit.HERE / "loop.wav"), "rb") as track:
            self.assertEqual(track.getparams()[:4], (1, 2, odd_hit.RATE, len(samples)))
            data = track.readframes(len(samples))
            recorded = struct.unpack(f"<{len(samples)}h", data)
            self.assertLessEqual(max(abs(x - y) for x, y in zip(samples, recorded)), 1)

    def test_detector_tracks_a_moved_hit(self):
        reference = odd_hit.synthesize(odd_hit.PATTERN * 2, seed=71)
        for index in (0, 4, 16, 31):
            pattern = odd_hit.PATTERN
            loop = odd_hit.synthesize(pattern[:index] + "*" + pattern[index + 1:], seed=34)
            scores = odd_hit.detect(reference, loop)
            self.assertEqual(scores.index(max(scores)), index)

    def test_listening_challenge(self):
        from listening import button, clips

        reference = odd_hit.synthesize(odd_hit.PATTERN * 4, seed=78)
        scores = {}
        for label, samples in clips().items():
            name = "loop.wav" if label == "B" else f"loop-{label}.wav"
            with wave.open(str(odd_hit.HERE / name), "rb") as track:
                self.assertEqual(track.getframerate(), odd_hit.RATE)
                self.assertEqual(len(samples), track.getnframes())
                data = track.readframes(len(samples))
                audio = struct.unpack(f"<{len(samples)}h", data)
            self.assertLessEqual(max(abs(x - y) for x, y in zip(samples, audio)), 1)
            scores[label] = max(odd_hit.detect(reference, audio))
            svg = (odd_hit.HERE / f"play-{label}.svg").read_text(encoding="utf-8")
            self.assertEqual(svg.strip(), button(label, audio).strip())
        self.assertGreater(scores["B"], 5 * max(scores["A"], scores["C"]))

