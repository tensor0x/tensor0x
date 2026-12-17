"""Train a tiny classifier on interleaved spirals using NumPy and manual gradients."""

import numpy as np

STEPS = (0, 80, 400)


def sample(seed, per_class=120):
    rng = np.random.default_rng(seed)
    radius = np.tile(np.linspace(0.085, 1.0, per_class), 2)
    label = np.repeat([0.0, 1.0], per_class)
    angle = 6.5 * radius + label * np.pi + rng.normal(0, 0.10, radius.shape)
    x = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return x + rng.normal(0, 0.022, x.shape), label[:, None]


def initialize():
    rng = np.random.default_rng(821)
    weights = []
    for n, m in ((2, 24), (24, 24), (24, 1)):
        weights.extend([rng.normal(0, np.sqrt(2 / (n + m)), (n, m)), np.zeros(m)])
    return weights


def forward(x, weights):
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h1, h2, h2 @ w3 + b3


def loss_grad(x, y, weights):
    h1, h2, z = forward(x, weights)
    loss = np.mean(np.logaddexp(0, z) - y * z)
    # Binary cross-entropy differentiated with respect to the logits.
    dz = (1 / (1 + np.exp(-z)) - y) / len(x)
    d2 = (dz @ weights[4].T) * (1 - h2 ** 2)
    d1 = (d2 @ weights[2].T) * (1 - h1 ** 2)
    return loss, [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ dz, dz.sum(0)]


def train(steps=STEPS, rate=0.025):
    x, y = sample(12)
    params = initialize()
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for t in range(max(steps) + 1):
        loss, gradients = loss_grad(x, y, params)
        if t in steps:
            yield t, loss, [p.copy() for p in params]
        if t == max(steps):
            break
        for i, g in enumerate(gradients):
            first[i] = 0.9 * first[i] + 0.1 * g
            second[i] = 0.999 * second[i] + 0.001 * g ** 2
            m = first[i] / (1 - 0.9 ** (t + 1))
            v = second[i] / (1 - 0.999 ** (t + 1))
            params[i] -= rate * m / (np.sqrt(v) + 1e-8)


def accuracy(weights):
    x, y = sample(99, 500)
    logits = forward(x, weights)[-1]
    return np.mean((logits > 0) == y)


if __name__ == "__main__":
    for step, loss, params in train():
        print(f"{step:3d} updates | train loss {loss:.4f} | test accuracy {accuracy(params):.1%}")

