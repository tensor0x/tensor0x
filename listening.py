"""Build the listening test from the same drum machine used by odd_hit.py."""

import struct
import wave

from odd_hit import HERE, PATTERN, RATE, experiment, synthesize


def clips():
    return {
        "A": synthesize(PATTERN, seed=44),
        "B": experiment()[0],
        "C": synthesize(PATTERN, seed=29),
    }


def button(label, samples):
    def peak(i):
        section = samples[i * len(samples) // 177:(i + 1) * len(samples) // 177]
        return 1 + round(24 * (max(map(abs, section)) / 28000) ** 0.58)

    peaks = [peak(i) for i in range(177)]
    path = "".join(f"M{115+2*i} {54-p}v{2*p}" for i, p in enumerate(peaks))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="480" height="148" viewBox="0 -20 480 148">
<title>Listen to loop {label}</title>
<rect width="480" height="108" fill="#050505"/>
<path d="M18 32v44l31-22Z" fill="#eee"/>
<text x="62" y="75" font-family="monospace" font-size="59" fill="#fff">{label}</text>
<path d="{path}" stroke="#ddd" stroke-width="2"/>
<path d="M115 15h354M115 93h354" stroke="#444"/>
</svg>
"""


if __name__ == "__main__":
    for label, samples in clips().items():
        if label != "B":
            with wave.open(str(HERE / f"loop-{label}.wav"), "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                audio.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        (HERE / f"play-{label}.svg").write_text(button(label, samples), encoding="utf-8")
