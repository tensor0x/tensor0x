"""Numerical checks for the two visual experiments."""

import json
from pathlib import Path
import unittest

import numpy as np

import rank
import spirals


class ModelTests(unittest.TestCase):
    def test_backpropagation(self):
        x, y = spirals.sample(8, 8)
        params = spirals.initialize()
        _, grads = spirals.loss_grad(x, y, params)
        eps = 1e-5
        for p, g in zip(params, grads):
            idx = np.unravel_index(np.argmax(abs(g)), g.shape)
            old = p[idx]
            p[idx] = old + eps
            plus = spirals.loss_grad(x, y, params)[0]
            p[idx] = old - eps
            minus = spirals.loss_grad(x, y, params)[0]
            p[idx] = old
            self.assertAlmostEqual(g[idx], (plus - minus) / (2 * eps), places=7)

    def test_spirals(self):
        runs = list(spirals.train())
        self.assertEqual([step for step, _, _ in runs], [0, 80, 400])
        self.assertLess(runs[-1][1], runs[0][1] / 10)
        self.assertGreater(spirals.accuracy(runs[-1][2]), .98)

    def test_disc(self):
        pixels = rank.matrix()
        self.assertEqual(pixels.shape, (256, 256))
        previous = 0
        for k, energy, approx in rank.approximations(pixels):
            relative = np.linalg.norm(pixels - approx) / np.linalg.norm(pixels)
            self.assertAlmostEqual(energy + relative**2, 1.0, places=8)
            self.assertGreater(energy, previous)
            previous = energy
        self.assertGreater(previous, .99)

    def test_notebook_syntax(self):
        doc = json.loads(Path(__file__).with_name('lab.ipynb').read_text(encoding='utf8'))
        for cell in doc['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
