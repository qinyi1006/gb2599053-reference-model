"""Reference-output and buffer-safety checks; NumPy is the independent oracle."""
import itertools
import math
import random
import unittest

import numpy as np

from model import LoopNest, simulate


class ModelTests(unittest.TestCase):
    def check_permutation(self, shape, axes, tile, **kwargs):
        # A deterministic irregular pattern is less likely to hide address errors
        # than a constant or short periodic tensor.
        random_data = random.Random(2026 + math.prod(shape))
        data = [random_data.randrange(256) for _ in range(math.prod(shape))]
        actual = simulate(data, shape, axes, tile, **kwargs)
        expected = np.asarray(data, dtype=np.uint8).reshape(shape).transpose(axes)
        self.assertEqual(actual['output_shape'], expected.shape)
        self.assertEqual(actual['output'], expected.ravel().tolist())
        self.assertEqual(actual['stats']['payload_bytes'], len(data))
        self.assertEqual(actual['trace'][-1]['produced'], actual['stats']['tiles'])
        self.assertEqual(actual['trace'][-1]['consumed'], actual['stats']['tiles'])
        banks = kwargs.get('banks', 2)
        # Reconstruct availability from the *previous* tick, independent of
        # internal assertions, and ensure no concurrently accessed bank aliases.
        p0 = w0 = 0
        for row in actual['trace']:
            if row['read']:
                self.assertLess(p0 - w0, banks)
            if row['write']:
                self.assertGreater(p0, w0)
            if row['read'] and row['write']:
                read_bank = row['read'].split(',')[1]
                write_bank = row['write'].split(',')[1]
                self.assertNotEqual(read_bank, write_bank)
            self.assertIn(row['produced'] - p0, (0, 1))
            self.assertIn(row['consumed'] - w0, (0, 1))
            p0, w0 = row['produced'], row['consumed']
            self.assertTrue(0 <= p0 - w0 <= banks)
        return actual

    def test_all_permutations_2d_3d_4d(self):
        for shape, tile in [((5, 7), (3, 4)), ((2, 3, 5), (1, 2, 3)),
                            ((2, 3, 2, 4), (1, 2, 2, 3))]:
            for axes in itertools.permutations(range(len(shape))):
                with self.subTest(shape=shape, axes=axes):
                    self.check_permutation(shape, axes, tile, burst=4, source_offset=1)

    def test_tail_tiles_and_oversized_tile(self):
        result = self.check_permutation((5, 7), (1, 0), (3, 4), burst=4)
        self.assertEqual(result['tile_shapes'], [(3, 4), (3, 3), (2, 4), (2, 3)])
        large = self.check_permutation((5, 7), (1, 0), (8, 9), burst=128,
                                       source_offset=127)
        self.assertEqual(large['tile_shapes'], [(5, 7)])

    def test_one_and_two_banks_with_backpressure(self):
        for banks in (1, 2):
            for read_period, write_period in ((1, 1), (1, 5), (7, 1), (3, 5)):
                with self.subTest(banks=banks, periods=(read_period, write_period)):
                    result = self.check_permutation((9, 11), (1, 0), (4, 3), burst=8,
                                                    banks=banks, source_offset=5,
                                                    read_period=read_period,
                                                    write_period=write_period)
                    if banks == 1:
                        self.assertEqual(result['stats']['concurrent_io_ticks'], 0)
                    self.assertGreater(result['stats']['writer_empty_stall_ticks'], 0)
        fast_reader = self.check_permutation((9, 11), (1, 0), (4, 3), burst=8,
                                            banks=2, write_period=5)
        self.assertGreater(fast_reader['stats']['reader_full_stall_ticks'], 0)
        self.assertGreater(fast_reader['stats']['concurrent_io_ticks'], 0)

    def test_random_shapes_alignments_and_schedules(self):
        rng = random.Random(2599053)
        for case in range(80):
            rank = rng.randint(1, 4)
            shape = tuple(rng.randint(1, 5) for _ in range(rank))
            tile = tuple(rng.randint(1, 6) for _ in range(rank))
            axes = list(range(rank))
            rng.shuffle(axes)
            with self.subTest(case=case, shape=shape, axes=axes):
                self.check_permutation(shape, axes, tile, burst=rng.choice([1, 2, 4, 7, 16]),
                                       source_offset=rng.randrange(16), banks=rng.randint(1, 3),
                                       read_period=rng.randint(1, 4), write_period=rng.randint(1, 5))

    def test_loop_nest_strides(self):
        # Column-first external memory -> row-first buffer, with base offsets.
        loops = LoopNest((2, 3), (1, 2), (3, 1), memory_base=9, buffer_base=2)
        self.assertEqual(list(loops.addresses()), [(9, 2), (11, 3), (13, 4),
                                                  (10, 5), (12, 6), (14, 7)])
        with self.assertRaises(ValueError):
            list(LoopNest((2, 3), (1,), (3, 1)).addresses())
        with self.assertRaises(ValueError):
            list(LoopNest((2, 0), (1, 2), (3, 1)).addresses())

    def test_invalid_configuration(self):
        defaults = dict(data=[0, 1, 2, 3, 4, 5], shape=(2, 3), axes=(1, 0), tile_shape=(1, 2))
        bad = [dict(shape=()), dict(shape=(0, 3)), dict(shape=(-2, 3)),
               dict(shape=(2.0, 3)), dict(tile_shape=(1,)), dict(tile_shape=(1, 0)),
               dict(axes=(0, 0)), dict(axes=(1,)), dict(axes=(0, 2)),
               dict(axes=(1.0, 0.0)), dict(axes=(True, False)),
               dict(burst=0), dict(banks=0), dict(read_period=0), dict(write_period=-1),
               dict(source_offset=-1), dict(source_offset=0.5), dict(data=[0, 1]),
               dict(data=[0, 1, 2, 3, 4, 256]), dict(data=[0, 1, 2, 3, 4, -1])]
        for update in bad:
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    simulate(**(defaults | update))


if __name__ == '__main__':
    unittest.main()
