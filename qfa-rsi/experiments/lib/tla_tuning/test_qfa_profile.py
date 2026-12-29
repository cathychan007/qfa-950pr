import csv
import tempfile
from pathlib import Path
import unittest

from .qfa_profile import audit


class TestQfaProfile(unittest.TestCase):

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "kernel_details.csv"
        self.receipts = [(key * 64, "op_" + key, (56, 1, 1)) for key in "abbaabba"]
        with self.path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Device_id", "Name", "Duration(us)", "Block Num"])
            for _, name, _ in self.receipts:
                w.writerow([1, name, 12 if name == "op_a" else 8, 56])

    def test_paired(self):
        report = audit(self.path, self.receipts, 1, 56, 4)
        self.assertEqual(report["speedup"], 1.5)
        self.assertEqual(report["stability"]["reference_over_candidate_by_order"], [1.5, 1.5])

    def test_v2_reference(self):
        report = audit(self.path, self.receipts, 1, 56, 4, "v2")
        self.assertEqual(report["v2_us"], 12)
        self.assertNotIn("v3_us", report)
        self.assertEqual(set(report["routes"]), {"v2", "candidate"})
        self.assertEqual(report["speedup"], 1.5)

    def test_reject_drift(self):
        for device, blocks in [(0, 56), (1, 48)]:
            with self.assertRaises(ValueError):
                audit(self.path, self.receipts, device, blocks, 4)
        for receipts in [
                self.receipts[:-1], self.receipts[1:] + self.receipts[:1],
                self.receipts[:-1] + [("f" * 64, "op_a", (56, 1, 1))]
        ]:
            with self.assertRaises(ValueError):
                audit(self.path, receipts, 1, 56, 4)

    def test_invalid_duration(self):
        original = self.path.read_text()
        for val in ("nan", "-1", "inf", "0"):
            self.path.write_text(original.replace(",12,", f",{val},"))
            with self.assertRaisesRegex(ValueError, "positive finite"):
                audit(self.path, self.receipts, 1, 56, 4)

    def test_group_boundaries(self):
        # Four BF16 registers use even lanes. The next deinterleave
        # joins the even/odd pairs belonging to each contiguous MX group.
        regs = [[i // 2 + 64 * k if i % 2 == 0 else None for i in range(128)] for k in range(4)]
        full = (regs[0] + regs[1])[::2] + (regs[2] + regs[3])[::2]
        for g in range(8):
            pairs = list(zip(full[::2], full[1::2]))[g * 16:(g + 1) * 16]
            self.assertEqual([i for pair in pairs for i in pair], list(range(32 * g, 32 * g + 32)))
