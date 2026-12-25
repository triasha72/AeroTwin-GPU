import math
import unittest

from aerotwin.cli import smoke
from aerotwin.data.splits import split_groups
from aerotwin.evaluation.metrics import relative_l2
from aerotwin.physics.stencil import laplacian_periodic


class PhysicsTests(unittest.TestCase):
    def test_constant_field(self) -> None:
        self.assertEqual(laplacian_periodic([[3.0] * 5] * 4, 0.1, 0.2), [[0.0] * 5] * 4)

    def test_rectangular_anisotropic_spacing(self) -> None:
        field = [[math.cos(x * math.pi / 2) for x in range(4)] for _ in range(3)]
        result = laplacian_periodic(field, 0.5, 2.0)
        self.assertAlmostEqual(result[0][0], -8.0)

    def test_second_order_convergence(self) -> None:
        coarse = float(smoke(16)["relative_l2"])
        fine = float(smoke(32)["relative_l2"])
        self.assertGreater(coarse / fine, 3.9)
        self.assertLess(coarse / fine, 4.1)

    def test_invalid_grid(self) -> None:
        with self.assertRaises(ValueError):
            laplacian_periodic([[1.0] * 3] * 3, 0.0, 1.0)

    def test_ragged_grid(self) -> None:
        with self.assertRaises(ValueError):
            laplacian_periodic([[1.0] * 3, [1.0], [1.0] * 3], 1.0, 1.0)


class MetricTests(unittest.TestCase):
    def test_identity_and_scale(self) -> None:
        self.assertEqual(relative_l2([3.0, 4.0], [3.0, 4.0]), 0.0)
        self.assertEqual(relative_l2([6.0, 8.0], [3.0, 4.0]), 1.0)

    def test_invalid_targets(self) -> None:
        for p, t in [([0.0], [0.0]), ([1.0], []), ([math.nan], [1.0])]:
            with self.subTest(p=p, t=t), self.assertRaises(ValueError):
                relative_l2(p, t)


class SplitTests(unittest.TestCase):
    def test_disjoint_reproducible_and_complete(self) -> None:
        ids = [str(i) for i in range(20)] * 2
        result = split_groups(ids)
        self.assertEqual(result, split_groups(reversed(ids)))
        parts = [set(part) for part in result.values()]
        self.assertEqual(set.union(*parts), set(ids))
        self.assertEqual(sum(map(len, parts)), len(set(ids)))
        self.assertTrue(all(parts))

    def test_small_dataset(self) -> None:
        self.assertEqual([len(v) for v in split_groups(["a", "b", "c"]).values()], [1, 1, 1])
        with self.assertRaises(ValueError):
            split_groups(["a", "a"])


if __name__ == "__main__":
    unittest.main()
