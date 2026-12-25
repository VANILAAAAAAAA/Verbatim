import unittest
from pathlib import Path

import numpy as np
import torch

from verbatim.data import SPLITS, read_input, read_seed, read_split
from verbatim.flow import STEPS, path_time, predict, states, target_path, view_weights
from verbatim.losses import view_loss
from verbatim.metrics import ssim
from verbatim.observations import project
from verbatim.realx3d import SETTINGS, cameras, groups

ROOT = Path(__file__).resolve().parents[1]


class ConstantNet:
    """Stands in for the network, returns velocity 1 everywhere and reads view 2."""

    def __init__(self):
        self.text = torch.zeros(1, 1, 1)
        self.times = []

    def transformer(self, hidden_states, timestep, **kwargs):
        self.times.append(timestep.item())
        q, k = torch.ones(1, 4096, 2, 4), torch.zeros(1, 4096, 2, 4)
        k[:, 2048:3072] = 10
        self.record = dict.fromkeys(self.layers, (q, k))
        return (torch.ones_like(hidden_states),)


class ProjectionTest(unittest.TestCase):
    def test_shifted_cameras(self):
        """A plane at depth 2 seen by cameras that move sideways by 48, 16 and 32 pixels."""
        shifts = (48, 16, 32)
        target = read_input(ROOT / "examples/inputs/Laboratory_0010.npz")[0][0]
        raw = np.stack([target] + [np.roll(target, -s, axis=2) for s in shifts])
        K = np.tile(np.array([[500, 0, 255.5], [0, 500, 255.5], [0, 0, 1]], np.float32), (4, 1, 1))
        T = np.tile(np.eye(4, dtype=np.float32), (4, 1, 1))
        T[1:, 0, 3] = [s * 2 / 500 for s in shifts]
        Z = np.full((4, 512, 512), 2, np.float32)
        frames, masks, order = project(raw, K, T, Z, device="cpu")
        self.assertTrue(torch.equal(frames[0], torch.from_numpy(target)))
        self.assertTrue((masks[0] == 1).all())
        self.assertEqual(order, [0, 2, 3, 1])  # by decreasing coverage
        for i in (1, 2, 3):
            s = shifts[order[i] - 1]
            self.assertTrue((masks[i, :, : s // 4] == 1).all())
            self.assertTrue((masks[i, 1:-1, s // 4 + 1 : -1] == 0).all())
            error = (frames[i] - frames[0])[:, 8:-8, s + 8 : -8].abs()
            self.assertLess(error.mean(), 0.01)


class SamplerTest(unittest.TestCase):
    def setUp(self):
        self.c = torch.full((1, 2, 4, 2, 2), 0.25)
        self.eps = torch.randn(self.c.shape, generator=torch.Generator().manual_seed(4242))

    def test_path_of_the_target(self):
        clean, blurred, eps = torch.randn(3, 1, 2, 2, 2)
        for u, end in ((0.0, clean), (1.0, (blurred + eps) / 2)):
            t = path_time(torch.tensor([u]))
            z, v = target_path(clean, blurred, eps, t)
            torch.testing.assert_close(z, end)
            torch.testing.assert_close(z - t * v, clean)

    def test_references_follow_the_noise(self):
        z = torch.randn(1, 2, 2, 2)
        for t in (0.0, 0.25, 0.5):
            x = states(self.c, z, self.eps, torch.tensor([t]))
            self.assertTrue(torch.equal(x[:, :, 0], z))
            torch.testing.assert_close(x[:, :, 1:], ((1 - t) * self.c + t * self.eps)[:, :, 1:])

    def test_sampler(self):
        expected = (self.eps[:, :, 0] + self.c[:, :, 0]) / 2 - 0.5
        for joint in (False, True):
            with self.subTest(joint=joint):
                net = ConstantNet()
                out, weights = predict(net, self.c, None, 4242, joint=joint)
                torch.testing.assert_close(out, expected)
                self.assertEqual(weights.shape, (4, 32, 32))
                torch.testing.assert_close(weights.sum(0), torch.ones(32, 32))
                self.assertGreater(weights[2].min(), 0.99)
                self.assertEqual(len(net.times), STEPS)
                self.assertEqual(net.times[0], 500)


class LossTest(unittest.TestCase):
    def test_equal_keys_share_the_weight(self):
        q, k = torch.randn(1, 4096, 2, 4), torch.ones(1, 4096, 2, 4)
        torch.testing.assert_close(view_weights({17: (q, k)}), torch.full((4, 32, 32), 0.25))

    def test_view_loss_reaches_queries_and_keys(self):
        q, k = (torch.randn(1, 4096, 1, 4, requires_grad=True) for _ in range(2))
        frames = torch.randn(4, 3, 512, 512)
        view_loss({17: (q, k)}, frames, torch.zeros(1, 3, 512, 512)).backward()
        self.assertGreater(q.grad.norm(), 0)
        self.assertGreater(k.grad.norm(), 0)

    def test_ssim_of_equal_images(self):
        x = np.random.default_rng(0).uniform(0, 255, (64, 64, 3))
        self.assertAlmostEqual(ssim(x, x), 1.0)


class SplitTest(unittest.TestCase):
    def test_realx3d(self):
        cams = cameras()
        targets = {}
        for r in groups():
            targets.setdefault(r["id"], []).append(r["setting"])
            self.assertLessEqual({r[k] for k in ("target", "ref1", "ref2", "ref3")}, cams.keys())
        self.assertEqual(len(targets), 192)
        self.assertTrue(all(sorted(s) == sorted(SETTINGS) for s in targets.values()))
        seeds = {r["id"]: int(r["seed"]) for r in groups()}
        for path in (ROOT / "examples/inputs").glob("*.npz"):
            self.assertEqual(read_seed(path), seeds[path.stem])

    def test_motion(self):
        views = {r["view"] for r in read_split("views.csv")}
        with np.load(SPLITS / "kernels.npz") as f:
            kernels = {k: f[k] for k in f.files}
        for k in kernels.values():
            self.assertAlmostEqual(float(k.sum()), 1.0, places=4)
        rows = read_split("motion.csv")
        used = {
            r[k]
            for r in rows
            if r["dataset"] != "ScanNet++_iPhone"
            for k in ("target", "ref1", "ref2", "ref3")
        }
        self.assertEqual(len(rows), 925)
        self.assertLessEqual(used, views & kernels.keys())
        self.assertLessEqual({r["group"] for r in read_split("text.csv")}, kernels.keys())
        held = [r for r in read_split("reconstruction.csv") if r["dataset"] == "Hypersim"]
        self.assertEqual(len(held), 274)
        self.assertLessEqual({r["held_out"] for r in held}, views)

    def test_training_scenes_are_held_out(self):
        files = ("train.csv", "train_groups.csv", "train_initial.csv")
        train = {r["scene"] for name in files for r in read_split(name)}
        test = {r["scene"] for r in read_split("motion.csv") if r["dataset"] == "Hypersim"}
        self.assertEqual((len(train), len(test)), (305, 30))
        self.assertFalse(train & test)


if __name__ == "__main__":
    unittest.main()
