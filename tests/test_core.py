import unittest
from unittest.mock import patch

import numpy as np

from beamqueue.data import partition
from beamqueue.experiment import paired
from beamqueue.policies import compile_model, examples, fit, predict, priority
from beamqueue.replay import Batch, Channel


def scene():
    x = np.full((17, 4, 64), -12.)
    x[0, :, 0] = 0
    x[1:, :, 1] = 0
    return x


class Protocol(unittest.TestCase):
    def test_partition(self):
        ids = np.repeat([1, 2, 3, 4, 5], [16, 17, 18, 19, 20])
        groups = list(partition(ids, np.ones((90, 64)), 1))
        self.assertEqual(len(groups), 1)
        _, members, db = groups[0]
        self.assertEqual(db.shape, (16, 4, 64))
        self.assertEqual({r["sequence"] for r in members}, {1, 2, 3, 4})
        self.assertEqual(db.max(), 0)

    def test_fragmented(self):
        with self.assertRaises(ValueError):
            list(partition(np.array([1, 2, 1]), np.ones((3, 64)), 1))

    def test_invalid_data(self):
        for val in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                list(partition(np.ones(4), np.full((4, 64), val), 1))

    def test_ratio_and_boundary(self):
        x = scene()
        x[1, :, 0] = [-3, -10*np.log10(2), 0, -4]
        b = Batch({"a": x[:2]}, 1)
        z = b.run("oldest")
        self.assertAlmostEqual(z["regret"][1, 0, 1], 3.01029995664)
        self.assertEqual(next(b.metrics(z, Channel()))["miss_pct"], 50)

    def test_no_future(self):
        x = scene()
        y = x.copy()
        y[6:] = 100 - y[6:]
        for name in ("round_robin", "oldest", "drop"):
            a, b = [Batch({"a": tr}).run(name) for tr in (x, y)]
            for field in a:
                np.testing.assert_array_equal(a[field][:6], b[field][:6])

    def test_invisible_alternative(self):
        x = scene()
        y = x.copy()
        y[1, 3, 9] = 999
        a, b = [Batch({"a": tr}).run("drop") for tr in (x, y)]
        np.testing.assert_array_equal(a["requested"][1], b["requested"][1])

    def test_flat(self):
        z = Batch({"a": scene()*0}).run("drop")
        self.assertEqual(z["regret"].max(), 0)

    def test_delay(self):
        x = scene()
        x[2:, :, 2] = 5
        z = Batch({"a": x}, 1).run("round_robin", channel=Channel(2, 0))
        self.assertEqual(z["held"][:4, 0, 0].tolist(), [0, 0, 0, 1])
        self.assertEqual(z["regret"][3, 0, 0], 5)

    def test_no_duplicate_pending(self):
        z = Batch({"a": scene()}).run("drop", channel=Channel(3, .1))
        for i in range(1, 15):
            self.assertLessEqual(z["requested"][i:i+3].sum(0).max(), 1)

    def test_delayed_feature(self):
        seen = []
        def watch(name, bonus, x, model, t, k):
            seen.append(x.copy())
            return priority(name, bonus, x, model, t, k)
        with patch("beamqueue.replay.priority", watch):
            Batch({"a": scene()}, 1).run("round_robin", channel=Channel(2, 0))
        self.assertEqual(seen[2][0, 0, 2], 0)
        self.assertEqual(seen[2][0, 0, 0], 2)

    def test_lost_and_charged(self):
        b = Batch({"a": scene()})
        ch = Channel(1, 1, 2)
        z = b.run("oldest", channel=ch)
        self.assertEqual(z["delivered"].sum(), 0)
        self.assertEqual(z["held"].max(), 0)
        row = next(b.metrics(z, ch))
        self.assertEqual(row["readings"], 4*64+16*(4+128))
        self.assertEqual(row["miss_pct"], 100)
        z["requested"][1, 0] = 0
        with self.assertRaises(ValueError):
            next(b.metrics(z, ch))

    def test_manual_schedule(self):
        b = Batch({"a": scene()[:6]}, 1)
        ch = Channel(1, 0)
        z = b.run("round_robin", channel=ch)
        # After acquisition, 4, 3, 2, 1, 0 of the four links are stale.
        self.assertEqual(next(b.metrics(z, ch))["miss_pct"], 50)

    def test_impossible(self):
        for args in [(1, 1.1, 1), (3, .2, 2), (0, 0, 1), (1.5, 0, 1)]:
            with self.assertRaises(ValueError):
                Channel(*args)

    def test_training_labels(self):
        rows = examples({"a": scene()})
        self.assertEqual(rows[0, -2:].tolist(), [1, 1])
        self.assertEqual(rows[4, -2:].tolist(), [0, 0])
        model = compile_model(fit(rows, "value"))
        y = predict(model, rows[:, :5])
        self.assertGreater(y[0], y[4])

    def test_pairing(self):
        rows = [dict(cell="S9-01", method=m, miss_pct=p) for m, p in zip("ab", [7, 4])]
        self.assertEqual(paired(rows, "a", "b")["lo"], 3)
        with self.assertRaises(KeyError):
            paired(rows[:1], "a", "b")


if __name__ == "__main__":
    unittest.main()
