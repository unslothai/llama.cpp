# SPDX-License-Identifier: AGPL-3.0-only
"""CPU check of Inkling FA warp and block votes. Run with Python 3."""
import math
import random


def test_inkling_mask_tiles():
    dead = -math.inf
    rng = random.Random(9321)
    for queries, cols, width, threads in [(1, 1, 32, 32), (2, 2, 64, 64),
                                          (3, 4, 64, 128), (4, 4, 64, 128),
                                          (2, 2, 64, 128), (3, 4, 32, 128),
                                          (4, 4, 32, 128)]:
        for n, start in [(2048, 0), (4608, 4595), (4608, 197), (8192, 315)]:
            stride = n + 11
            mask = [1.0] * (stride * cols)
            for q in range(queries):
                for k in range(n):
                    mask[q*stride + k] = 0.0 if (k - start - q) % n < 1024 else dead
            for case in range(4):
                if case == 1:  # packed holes and a completely masked first query
                    for k in range(n):
                        mask[k] = dead
                    for _ in range(29):
                        mask[(queries-1)*stride + rng.randrange(n)] = -65504.0
                if case == 2:
                    for q in range(queries):
                        mask[q*stride:q*stride+n] = [dead] * n
                if case == 3:  # a single live cell in the final valid query
                    mask[(queries-1)*stride + n-1] = -0.125
                seen = set()
                for split in range(21):
                    for base in range(split*width, n, 21*width):
                        live = False
                        for lane in range(threads):
                            for i in range(lane, cols*width, threads):
                                q, k = divmod(i, width)
                                live |= q < queries and mask[q*stride + base + k] != dead
                        ref = any(x != dead for q in range(queries)
                                  for x in mask[q*stride+base:q*stride+base+width])
                        assert live == ref
                        if live:
                            seen.update(range(base, base+width))
                for q in range(queries):
                    # Finite index bias, sentinel bins, and a sink. Visit live keys in order.
                    def reduce_keys(indices):
                        numerator, denominator = 0.0, 1.0
                        for k in indices:
                            bias = 0.0 if k % 9 == 0 else (k % 17 - 8) / 8
                            w = math.exp(mask[q*stride + k] + bias + (k % 31) / 16)
                            numerator += ((k % 29) - 14) * w
                            denominator += w
                        return numerator, denominator
                    assert reduce_keys(range(n)) == reduce_keys(sorted(seen))


if __name__ == "__main__":
    test_inkling_mask_tiles()
    print("112 indexed-mask cases passed")
