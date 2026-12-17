"""GB2599053A-inspired functional / abstract-tick model. Pure Python 3.10+.

One element is one byte. Ticks are model scheduling steps, not RTL/DRAM cycles.
Source: description [0082]-[0098], [00115]-[00117].
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path


def strides(shape):
    """Row-major strides in byte/element units."""
    return tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))


@dataclass(frozen=True)
class LoopNest:
    counts: tuple[int, ...]
    memory_strides: tuple[int, ...]
    buffer_strides: tuple[int, ...]
    memory_base: int = 0
    buffer_base: int = 0

    def addresses(self):
        """Independent external-memory and internal-buffer address generators."""
        if not (len(self.counts) == len(self.memory_strides) == len(self.buffer_strides)):
            raise ValueError("loop dimensions do not match")
        if any(n <= 0 for n in self.counts):
            raise ValueError("loop counts must be positive")
        for index in itertools.product(*(range(n) for n in self.counts)):
            yield (self.memory_base + sum(i * s for i, s in zip(index, self.memory_strides)),
                   self.buffer_base + sum(i * s for i, s in zip(index, self.buffer_strides)))


def burst_groups(addresses, burst):
    """Coalesce successive loop accesses to the same aligned external burst.

    No cache: revisiting the same burst later incurs another transaction.
    Each group carries a byte mask and the corresponding buffer addresses.
    """
    groups = []
    for memory_address, buffer_address in addresses:
        aligned = memory_address // burst * burst
        if not groups or groups[-1][0] != aligned:
            groups.append((aligned, []))
        groups[-1][1].append((memory_address, buffer_address))
    return groups


@dataclass
class Tile:
    origin: tuple[int, ...]
    shape: tuple[int, ...]
    reads: list
    writes: list


def make_tiles(shape, axes, tile_shape, burst, source_base, destination_base):
    """Reader traverses input dimensions; writer traverses output dimensions.

    Edge loop bounds are shortened, following the principle of [0096]-[0098].
    The chosen C-order convention differs from the patent's column-first example.
    """
    source_strides = strides(shape)
    output_shape = tuple(shape[a] for a in axes)
    output_strides = strides(output_shape)
    destination_strides = tuple(output_strides[axes.index(a)] for a in range(len(shape)))
    tiles = []
    for origin in itertools.product(*(range(0, n, t) for n, t in zip(shape, tile_shape))):
        counts = tuple(min(t, n - start) for t, n, start in zip(tile_shape, shape, origin))
        buffer_strides = strides(counts)
        reader = LoopNest(counts, source_strides, buffer_strides,
                          source_base + sum(i * s for i, s in zip(origin, source_strides)))
        writer = LoopNest(tuple(counts[a] for a in axes),
                          tuple(destination_strides[a] for a in axes),
                          tuple(buffer_strides[a] for a in axes),
                          destination_base + sum(i * s for i, s in zip(origin, destination_strides)))
        tiles.append(Tile(origin, counts, burst_groups(reader.addresses(), burst),
                          burst_groups(writer.addresses(), burst)))
    return output_shape, tiles


def simulate(data, shape, axes, tile_shape, *, burst=8, banks=2,
             read_period=1, write_period=1, source_offset=0):
    """Permute a flat byte tensor using a bounded ring of internal buffer banks.

    P = fully produced tiles; W = fully consumed tiles.
    Reader starts only if P-W < banks; writer starts only if P > W.
    Both decisions use counters at the start of the tick. A bank is released
    only after its final write. Periods model simple deterministic backpressure.
    """
    shape, axes, tile_shape = tuple(shape), tuple(axes), tuple(tile_shape)
    if (not shape or len(shape) != len(tile_shape)
            or any(type(a) is not int for a in axes)
            or sorted(axes) != list(range(len(shape)))):
        raise ValueError("shape/tile rank must match and axes must be a permutation")
    if any(type(n) is not int or n <= 0 for n in (*shape, *tile_shape, burst, banks, read_period, write_period)):
        raise ValueError("dimensions, burst, banks and periods must be positive integers")
    if type(source_offset) is not int or source_offset < 0:
        raise ValueError("source_offset must be a nonnegative integer")
    if len(data) != math.prod(shape) or any(type(x) is not int or not 0 <= x <= 255 for x in data):
        raise ValueError("data must contain exactly prod(shape) unsigned bytes")
    size = len(data)
    destination_base = ((source_offset + size + burst - 1) // burst + 1) * burst
    memory_size = ((destination_base + size + burst - 1) // burst) * burst
    memory = [-1] * memory_size
    memory[source_offset:source_offset + size] = data
    output_shape, tiles = make_tiles(shape, axes, tile_shape, burst, source_offset, destination_base)
    bank_capacity = math.prod(tile_shape)
    buffers = [[None] * bank_capacity for _ in range(banks)]
    produced = consumed = read_step = write_step = tick = 0
    read_transactions = write_transactions = full_stalls = empty_stalls = 0
    trace = []
    while consumed < len(tiles):
        p0, w0 = produced, consumed
        can_read = produced < len(tiles) and p0 - w0 < banks
        can_write = w0 < p0
        read_event = write_event = ""
        if produced < len(tiles) and not can_read:
            full_stalls += 1
        if consumed < len(tiles) and not can_write:
            empty_stalls += 1
        if can_read and tick % read_period == 0:
            bank = produced % banks
            if read_step == 0:
                buffers[bank] = [None] * bank_capacity
            aligned, pairs = tiles[produced].reads[read_step]
            # Fetch the entire aligned burst, but retain only this tile's bytes.
            payload = memory[aligned:aligned + burst]
            assert len(payload) == burst
            for address, slot in pairs:
                buffers[bank][slot] = payload[address - aligned]
            read_event = f"tile={produced},bank={bank},burst={aligned}"
            read_transactions += 1
            read_step += 1
            if read_step == len(tiles[produced].reads):
                assert all(x is not None for x in buffers[bank][:math.prod(tiles[produced].shape)])
                produced += 1
                read_step = 0
        if can_write and tick % write_period == 0:
            bank = consumed % banks
            aligned, pairs = tiles[consumed].writes[write_step]
            for address, slot in pairs:
                value = buffers[bank][slot]
                assert value is not None, "writer consumed an uninitialised buffer byte"
                assert memory[address] == -1, "destination byte written twice"
                memory[address] = value  # masked write: preserve unrelated bytes
            write_event = f"tile={consumed},bank={bank},burst={aligned}"
            write_transactions += 1
            write_step += 1
            if write_step == len(tiles[consumed].writes):
                consumed += 1
                write_step = 0
        assert 0 <= produced - consumed <= banks
        trace.append(dict(tick=tick, produced=produced, consumed=consumed,
                          completed_unreleased_tiles=produced - consumed,
                          read=read_event, write=write_event))
        tick += 1
    output = memory[destination_base:destination_base + size]
    assert all(x != -1 for x in output)
    assert memory[source_offset:source_offset + size] == list(data)
    assert all(x == -1 for x in memory[destination_base + size:])
    stats = dict(ticks=tick, tiles=len(tiles), read_bursts=read_transactions,
                 write_bursts=write_transactions, burst_bytes=burst,
                 read_bus_bytes=read_transactions * burst,
                 write_bus_bytes=write_transactions * burst,
                 payload_bytes=size, buffer_bytes=banks * bank_capacity,
                 reader_full_stall_ticks=full_stalls, writer_empty_stall_ticks=empty_stalls,
                 concurrent_io_ticks=sum(bool(t['read'] and t['write']) for t in trace))
    return dict(output=output, output_shape=output_shape, stats=stats, trace=trace,
                tile_shapes=[t.shape for t in tiles])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shape', nargs='+', type=int, default=[5, 7])
    parser.add_argument('--axes', nargs='+', type=int, default=[1, 0])
    parser.add_argument('--tile', nargs='+', type=int, default=[3, 4])
    parser.add_argument('--burst', type=int, default=4)
    parser.add_argument('--banks', type=int, default=2)
    parser.add_argument('--read-period', type=int, default=1)
    parser.add_argument('--write-period', type=int, default=2)
    parser.add_argument('--source-offset', type=int, default=1)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    data = [i % 256 for i in range(math.prod(args.shape))]
    try:
        result = simulate(data, args.shape, args.axes, args.tile, burst=args.burst,
                          banks=args.banks, read_period=args.read_period,
                          write_period=args.write_period, source_offset=args.source_offset)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'trace.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result['trace'][0].keys())
        writer.writeheader()
        writer.writerows(result['trace'])
    summary = {k: v for k, v in result.items() if k != 'trace'}
    summary['input_shape'] = args.shape
    summary['input'] = data
    summary['axes'] = args.axes
    (args.out / 'result.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(result['stats'], indent=2))
    print(f"Saved {args.out / 'result.json'} and {args.out / 'trace.csv'}")


if __name__ == '__main__':
    main()
