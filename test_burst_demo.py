"""Independent reference checks for the Figure 5 transaction example."""

import random
import unittest

from burst_demo import run_demo, transpose_bursts


class BurstDemoTests(unittest.TestCase):
    def test_known_transpose(self):
        self.assertEqual(transpose_bursts([1, 2, 3, 4, 5, 6], 2, 3, 2).output,
                         [1, 4, 2, 5, 3, 6])

    def test_non_aligned_example(self):
        result = run_demo()
        self.assertEqual(result["cases"]["baseline"]["read_bursts"], 14)
        self.assertEqual(result["cases"]["reuse_and_merge"]["read_bursts"], 10)
        self.assertEqual(result["cases"]["reuse_and_merge"]["prefetched_elements"], 124)

    def test_random_shapes_and_bounded_staging(self):
        rng = random.Random(2599053)
        for _ in range(75):
            rows, cols, burst = rng.randrange(1, 9), rng.randrange(1, 240), rng.randrange(1, 33)
            source = [rng.randrange(256) for _ in range(rows * cols)]
            expected = [v for column in zip(*(source[r * cols:(r + 1) * cols]
                                                for r in range(rows))) for v in column]
            for reuse in (False, True):
                for merge in (False, True):
                    result = transpose_bursts(source, rows, cols, burst,
                                              reuse_tail=reuse, merge_short_tail=merge)
                    self.assertEqual(result.output, expected)
                    self.assertLessEqual(result.peak_buffer_elements, 2 * rows * burst)
                    self.assertEqual(result.prefetched_elements, result.reused_elements)

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            transpose_bursts([], 0, 3)


if __name__ == "__main__":
    unittest.main()
