# Lab notes

Open [the notebook](./lab.ipynb) or [run it in Colab](https://colab.research.google.com/github/tensor0x/tensor0x/blob/main/lab.ipynb) to try the controls. For the scripts, use Python 3.11 or later in the repository root.

```sh
python -m pip install -r requirements.txt
python spirals.py
python odd_hit.py
python rank.py
python -m unittest -v
```

Run `python figures.py` to rebuild the plots. For the notebook in local Jupyter, install `ipywidgets` in the kernel environment as well.

## 01 / Two spirals

[spirals.py](./spirals.py) trains a 2 → 24 → 24 → 1 network with tanh hidden layers, binary cross-entropy and full-batch Adam updates. I used a fixed initialization and separate random seeds for training and evaluation. The two sets share the same grid of angles and radii up to sampling density, with independent position and angle noise.

The dots in the plots are the training examples. The thin contours are equally spaced in logit space within each panel. The thicker white contour is the zero logit, where the prediction switches classes. The stippled region is the positive class.

Try changing the learning rate in `train()` from 0.025 to 0.0025. Compare the boundaries after the same number of updates. The reported accuracy only measures this particular synthetic task.

## 02 / Odd hit

The [drum machine](./odd_hit.py) synthesizes all the samples. The detector has access to the step length and a collection of normal hits. It gets no labels for the edited audio.

The [listening test](./listening.py) uses different seeds for all three loops. The [walkthrough](./experiment.md) shows why a familiar sound played at the wrong time can evade a detector that scores individual hits.

## 03 / Low rank

[rank.py](./rank.py) reads the disc embedded in the [cover](./cover.svg). It averages each 4 × 4 block of grayscale values before computing the singular value decomposition.

For a matrix A with singular values σ, the rank-k approximation keeps the first k terms of the decomposition. The relative error is the Frobenius norm of the residual divided by the Frobenius norm of A. Its square equals one minus the fraction of energy retained. [The tests](./test_models.py) verify this identity at each plotted rank.

A high energy score can hide the loss of fine details. Compare the inner rings at ranks 4 and 64. The percentages measure signal energy, not the number of bytes saved.
