# Which hit sounds out of place?

[Listen to the two-bar loop](https://raw.githubusercontent.com/tensor0x/tensor0x/main/loop.wav). The high, ringing note in the second bar replaces a hi-hat.

![Waveform with the detected hit marked at step 23](./waveform.svg)

## Run it

From the repository root, run `python odd_hit.py` with Python 3.10 or later. It uses only the standard library and writes a fresh `loop.wav` next to the script.

The script synthesizes a clean reference loop with slight changes in pitch and volume. It then generates a separate 32-step loop with one sound replaced. The detector gets the samples and the step length. It never sees the drum pattern or the position of the edit.

## What the model hears

For each sixteenth note, the script measures three things.

| Feature | Measurement |
| --- | --- |
| Loudness | Root mean square amplitude |
| Brightness | Size of the changes between adjacent samples, relative to the signal |
| Decay | Fraction of energy left in the second half of the step |

Each feature is scaled by its range in the clean recording. The score is the mean Euclidean distance to the three closest clean steps. Higher scores mean less familiar sounds.

The highest score falls on **step 23**, about **1.90 seconds** in. Try changing `REPLACEMENT` to 5 and running the script again.

## What it misses

Change the ping to a kick by replacing `"*"` with `"K"` in `experiment()`. A kick in the wrong place can still sound like a perfectly ordinary kick to this model. It knows what individual hits sound like, but it has no sense of rhythm.

That distinction matters for security too. An unusual sequence of ordinary events can slip past a detector that looks at each event in isolation. This example always ranks the hits, even in a clean loop. A real alert would also need a threshold tested against normal variation.
