"""Find the odd hit in a two-bar drum loop. Run with Python 3.10+."""

import math
import random
import struct
import wave
from pathlib import Path

BPM = 174
RATE = 22050
STEP = round(60 * RATE / BPM / 4)
PATTERN = "K.h.S.hk.hK.S.hh" "K.k.S.hKhh.sS.hk"
REPLACEMENT = 23  # One-based, for the listener. Only used to make the test loop.
HERE = Path(__file__).resolve().parent


def synthesize(pattern, seed):
    """K = kick, S = snare, h = hat, k/s = ghost notes, * = a metallic ping."""
    rng = random.Random(seed)
    samples = []
    for hit in pattern:
        gain = rng.uniform(0.76, 0.90) * (0.62 if hit in "ks" else 1)
        pitch = rng.uniform(0.975, 1.025)
        prev = 0.0
        for i in range(STEP):
            t = i / RATE
            phase = math.tau * pitch * t
            noise = rng.uniform(-1, 1)
            if hit in "Kk":
                body = math.sin(phase * 53 + 13 * (1 - math.exp(-94 * t)))
                x = body * math.exp(-30 * t)
            elif hit in "Ss":
                x = (0.55 * math.sin(phase * 196) * math.exp(-55 * t)
                     + 0.65 * noise * math.exp(-32 * t))
            elif hit == "h":
                x = 0.24 * (noise - prev) * math.exp(-112 * t)
            elif hit == "*":
                x = (0.48 * math.sin(phase * 1150) + 0.32 * math.sin(phase * 1789))
                x *= math.exp(-20 * t)
            else:
                x = 0.0
            prev = noise
            edge = min(1, i / 14, (STEP - 1 - i) / 80)
            samples.append(round(28000 * gain * edge * x))
    return samples


def features(frame):
    """Measure loudness, brightness and how much energy survives the attack."""
    energy = sum(x * x for x in frame)
    if energy == 0:
        return (0.0, 0.0, 0.0)
    diff = sum((a - b) ** 2 for a, b in zip(frame, frame[1:]))
    tail = sum(x * x for x in frame[len(frame) // 2:])
    return (math.sqrt(energy / len(frame)) / 32768, math.sqrt(diff / energy), tail / energy)


def detect(reference, loop, k=3):
    """Fit a nearest-neighbor baseline on clean examples, then score each step."""
    def frames(samples):
        return [features(samples[i:i + STEP]) for i in range(0, len(samples), STEP)]

    train = frames(reference)
    scale = [max(column) - min(column) or 1.0 for column in zip(*train)]

    def distance(a, b):
        return math.sqrt(sum(((x - y) / s) ** 2 for x, y, s in zip(a, b, scale)))

    scores = []
    for frame in frames(loop):
        neighbors = sorted(distance(frame, example) for example in train)[:k]
        scores.append(sum(neighbors) / k)
    return scores


def experiment():
    clean = synthesize(PATTERN * 4, seed=78)
    changed = PATTERN[:REPLACEMENT - 1] + "*" + PATTERN[REPLACEMENT:]
    loop = synthesize(changed, seed=12)
    scores = detect(clean, loop)
    return loop, scores


if __name__ == "__main__":
    audio, scores = experiment()
    best = max(range(len(scores)), key=scores.__getitem__)
    print(f"Most unusual step: {best + 1} of {len(scores)} ({best * STEP / RATE:.2f} s)")
    for start in (0, 16):
        print(" ".join(f"{score:.2f}" for score in scores[start:start + 16]))
    with wave.open(str(HERE / "loop.wav"), "wb") as track:
        track.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        track.writeframes(struct.pack(f"<{len(audio)}h", *audio))
