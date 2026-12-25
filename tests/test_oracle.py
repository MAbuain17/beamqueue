import unittest

import numpy as np

from oracle import exhaustive, optimum


class Oracle(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(9)
        for n in range(2, 8):
            for _ in range(3):
                x = rng.normal(0, 3, size=(n, 4, 8))
                self.assertEqual(optimum(x), exhaustive(x))

    def test_flat(self):
        self.assertEqual(optimum(np.zeros((10, 4, 64))), 0)

    def test_step(self):
        x = np.zeros((5, 4, 64))
        x[1:, :, 3] = 5
        self.assertEqual(optimum(x), 4+3+2+1)
