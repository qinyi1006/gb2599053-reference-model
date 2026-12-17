"""GB2599053A Figure 5 inspired aligned-burst transpose example.

This is a functional transaction model, not RTL or a cycle/power model.
The input consists of packed, row-major uint8 lines. It is transposed into
an external output array. A bounded staging buffer uses *final output
addresses* as keys: extra bytes are placed at their destination immediately,
not kept as whole bus lines in a cache. See patent paragraphs 100--116.

Simplifications: stripe height equals the burst length, one reader/writer
executes sequentially, the final physical read may include padded bytes,
and output bus transactions are not simulated. The two-stripe staging
capacity is 2 * rows * burst_bytes, independent of the input line length.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass
class BurstResult:
    output: list[int]
    read_bursts: int
    bus_read_bytes: int
    prefetched_elements: int
    reused_elements: int
    peak_buffer_elements: int
    buffer_capacity_elements: int
    stripes: list[tuple[int, int]]
    read_addresses: list[int]


def transpose_bursts(
    source: Sequence[int], rows: int, cols: int, burst_bytes: int = 128,
    *, reuse_tail: bool = True, merge_short_tail: bool = True,
) -> BurstResult:
    """Transpose packed uint8 data using bounded staging and aligned reads.

    Set both flags false for the basic fixed-stripe implementation. Enabling
    reuse_tail places a burst's extra trailing bytes into the next stripe's
    final buffer positions. Leading bytes and bytes from another row are
    discarded, following the embodiment in paragraphs 108--109.
    """
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0
           for n in (rows, cols, burst_bytes)):
        raise ValueError("rows, cols and burst_bytes must be positive integers")
    if len(source) != rows * cols:
        raise ValueError("source length must equal rows * cols")
    if any(not isinstance(v, int) or not 0 <= v <= 255 for v in source):
        raise ValueError("source values must be uint8 integers")

    stripes = [(c, min(c + burst_bytes, cols))
               for c in range(0, cols, burst_bytes)]
    if merge_short_tail and len(stripes) > 1 and cols % burst_bytes:
        stripes[-2:] = [(stripes[-2][0], cols)]

    output = [0] * len(source)  # External destination memory, not staging.
    staging: dict[int, int] = {}
    capacity = 2 * rows * burst_bytes
    addresses: list[int] = []
    prefetched = reused = peak = 0

    for stripe_index, (begin, end) in enumerate(stripes):
        next_end = (stripes[stripe_index + 1][1]
                    if stripe_index + 1 < len(stripes) else end)
        for row in range(rows):
            line_base = row * cols
            col = begin
            while col < end:
                dst = col * rows + row
                if dst in staging:
                    reused += 1
                    col += 1
                    continue

                address = line_base + col
                burst_base = address // burst_bytes * burst_bytes
                addresses.append(burst_base)
                # A physical burst is aligned and always burst_bytes long.
                # Any bytes beyond the tensor belong to allocated padding
                # and are ignored; no out-of-range Python access is made.
                burst_end_col = min(cols, burst_base + burst_bytes - line_base)
                store_end = min(burst_end_col, end)
                if reuse_tail and end < cols:
                    store_end = min(burst_end_col, next_end)
                for c in range(col, store_end):
                    key = c * rows + row
                    assert key not in staging, "duplicate staged destination"
                    staging[key] = source[line_base + c]
                    if c >= end:
                        prefetched += 1
                col = min(store_end, end)
                peak = max(peak, len(staging))
                assert len(staging) <= capacity, "staging capacity exceeded"

        # Drain a complete stripe in transposed order, preserving only the
        # explicitly prepared part of the next stripe in the staging buffer.
        for col in range(begin, end):
            for row in range(rows):
                dst = col * rows + row
                output[dst] = staging.pop(dst)

    assert not staging, "unused prefetched elements remain"
    return BurstResult(output, len(addresses), len(addresses) * burst_bytes,
                       prefetched, reused, peak, capacity, stripes, addresses)


def run_demo(rows: int = 3, cols: int = 300, burst_bytes: int = 128) -> dict:
    source = [i % 256 for i in range(rows * cols)]
    reference = [source[r * cols + c] for c in range(cols) for r in range(rows)]
    cases = {}
    for label, reuse, merge in [
        ("baseline", False, False),
        ("merge_only", False, True),
        ("reuse_only", True, False),
        ("reuse_and_merge", True, True),
    ]:
        result = transpose_bursts(source, rows, cols, burst_bytes,
                                  reuse_tail=reuse, merge_short_tail=merge)
        assert result.output == reference, f"incorrect transpose: {label}"
        record = asdict(result)
        del record["output"]
        record["matches_reference"] = True
        cases[label] = record
    baseline = cases["baseline"]["read_bursts"]
    optimized = cases["reuse_and_merge"]["read_bursts"]
    return {
        "shape": [rows, cols], "burst_bytes": burst_bytes,
        "assumptions": "uint8, packed rows, padded backing allocation; reads only",
        "cases": cases,
        "read_burst_reduction_percent": 100 * (baseline - optimized) / baseline,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cols", type=int, default=300)
    parser.add_argument("--burst-bytes", type=int, default=128)
    args = parser.parse_args()
    try:
        print(json.dumps(run_demo(args.rows, args.cols, args.burst_bytes), indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
