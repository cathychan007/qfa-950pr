"""Check job ownership independently of the NPU launch and the numeric reference."""
from itertools import product
import unittest


def assignments(count, cores, reverse):
    return [range(cores - 1 - pid if reverse else pid, count, cores) for pid in range(cores)]


class TestSchedule(unittest.TestCase):
    def test_tiles(self):
        sizes = {1024, 1025, 1027, 13312, 20480}
        for n in (2048, 4096, 8192, 56 * 16, 56 * 32, 56 * 64, 56 * 128):
            sizes.update([n - 1, n, n + 1])
        for n, (hq, hk), packed, cores in product(
                sizes, [(4, 1), (8, 1), (8, 2), (16, 1)], (False, True), (48, 56)):
            kv = 16 if not packed or n < 4096 else (32 if n < 8192 else 64)
            nq = (n * hq + 63) // 64
            nk = ((n + kv - 1) // kv) * hk
            qs = assignments(nq, cores, False)
            keys = assignments(nk, cores, True)
            self.assertEqual(sorted(j for jobs in keys for j in jobs), list(range(nk)))
            # No scheduler can put fewer than this many cores in both partial waves.
            overlap = sum(len(q) > nq // cores and len(k) > nk // cores
                          for q, k in zip(qs, keys))
            self.assertEqual(overlap, max(0, nq % cores + nk % cores - cores))
            for streams, rows, schedule in [(1, 64 // hq, qs), (hk, kv, keys)]:
                totals = [0] * streams
                for jobs in schedule:
                    for step, job in enumerate(jobs):
                        first = (job // streams) * rows
                        live = min(rows, n - first)
                        self.assertGreater(live, 0)
                        self.assertEqual((job // cores) % 2, step % 2)
                        totals[job % streams] += live
                self.assertEqual(totals, [n] * streams)


if __name__ == "__main__":
    unittest.main()
