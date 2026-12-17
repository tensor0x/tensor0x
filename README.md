<p align="center"><img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/cover.svg" width="100%" alt="tensor0x — machine learning"></p>

<p align="center">I build small models in Python to understand how they work.<br>
Try changing the training step, moving a drum hit or rebuilding the discs above.</p>

<p align="center"><samp><a href="https://colab.research.google.com/github/tensor0x/tensor0x/blob/main/lab.ipynb">Run in Colab</a> &nbsp; / &nbsp; <a href="./lab.ipynb">View notebook</a> &nbsp; / &nbsp; <a href="./notes.md">Lab notes</a></samp></p>

<img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/spirals.svg" width="100%" alt="Two spirals. The decision boundary after 0, 80 and 400 training steps.">

**How does a network learn a spiral?** The white line traces the decision boundary of a network with two hidden layers as it trains.

<details>
<summary>Training results</summary>

The model trains on 240 synthetic points. I measured accuracy on 1,000 separately generated points from the same distribution.

| Updates | Training loss | Test accuracy |
| ---: | ---: | ---: |
| 0 | 0.7105 | 47.3% |
| 80 | 0.2596 | 85.4% |
| 400 | 0.0020 | 99.6% |

[Training code](./spirals.py) · [Gradient check](./test_models.py)

</details>

<img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/audio.svg" width="100%" alt="Odd hit. Nearest neighbors.">

**Which loop has the odd hit?** I replaced one hi-hat in a 174 BPM breakbeat. Listen for a metallic ping in the second bar.

<p align="center">
  <a href="https://raw.githubusercontent.com/tensor0x/tensor0x/main/loop-A.wav"><img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/play-A.svg" width="32%" alt="Listen to loop A"></a>
  <a href="https://raw.githubusercontent.com/tensor0x/tensor0x/main/loop.wav"><img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/play-B.svg" width="32%" alt="Listen to loop B"></a>
  <a href="https://raw.githubusercontent.com/tensor0x/tensor0x/main/loop-C.wav"><img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/play-C.svg" width="32%" alt="Listen to loop C"></a>
</p>

<details>
<summary>Reveal the answer</summary>

**Loop B, step 23** (1.90 seconds). A nearest-neighbor model found the same hit by comparing loudness, brightness and decay.

<img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/waveform.svg" width="100%" alt="Loop B with step 23 highlighted.">

[Detector](./odd_hit.py) · [What it misses](./experiment.md)

</details>

<img src="https://raw.githubusercontent.com/tensor0x/tensor0x/7003b4b24ab03af7d6a1916058eac3f1c6431792/disc.svg" width="100%" alt="Low rank. Reconstructions of the cover disc at ranks 1, 4, 16 and 64.">

**How much of the disc can four components capture?** At rank 4, the reconstruction keeps 92.87% of the matrix energy. Look at the rings around the center to see what’s missing.

<details>
<summary>Reconstruction results</summary>

I averaged the disc into a 256 × 256 grid, then kept the largest singular values and their corresponding vectors. Energy is the fraction of the sum of squared singular values retained.

| Rank | Retained energy | Relative error |
| ---: | ---: | ---: |
| 1 | 72.57% | 52.38% |
| 4 | 92.87% | 26.70% |
| 16 | 96.98% | 17.38% |
| 64 | 99.49% | 7.14% |

[Decomposition](./rank.py) · [Plotting code](./figures.py)

</details>
