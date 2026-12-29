"""CPU tests for the workload manifest and isolated dispatch changes."""
import ast
from pathlib import Path
import unittest

from cannbench.harness.qfa_28504 import spec27022 as spec


class TestPr27022(unittest.TestCase):
    def test_cases(self):
        rows = [1, 7, 17, 128, 192, 256, 512, 1024, 2048, 4096, 6656, 12800, 16384, 32768]
        self.assertEqual(spec.CASES["pr27022"], [(t, 8 * h, h, False) for h in (1, 2) for t in rows])

    def test_probe_isolation(self):
        ops = Path(__file__).resolve().parents[2] / "operators/qfa_28504"
        for name in ("v2", "v3", "reverse"):
            src = (ops / (name+".py")).read_text()
            before, after = ast.parse(src), ast.parse(spec.stage_for_probe(src))
            changes = [a.targets[0].id for a, b in zip(before.body, after.body, strict=True)
                       if ast.dump(a) != ast.dump(b)]
            self.assertEqual(changes, ["MIN_PREFILL_TOKENS", "_HEAD_LAYOUTS"])
            self.assertIn("MIN_PREFILL_TOKENS = 1024", src)

    def test_slot_bounds(self):
        for n in spec.TP2:
            pages = max(4, (1023 + n + 511) // 512)
            self.assertLess(1023 + n - 1, pages * 512)
            if n in spec.TEST:
                self.assertEqual(pages, 4)

    def test_gate_only(self):
        ops = Path(__file__).resolve().parents[2] / "operators/qfa_28504"

        def non_gate(name):
            tree = ast.parse((ops / name).read_bytes())
            return [ast.dump(n) for n in tree.body
                    if "sigmoid_mul" not in getattr(n, "name", "")
                    and getattr(n, "name", "") != "_gate_direct_kernel"]

        self.assertEqual(non_gate("reverse.py"), non_gate("optimized.py"))

    def test_gate_grid(self):
        # Run the actual Python launcher with stand-in tensors and kernel handles.
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        src = Path(__file__).resolve().parents[2] / "operators/qfa_28504/optimized.py"
        tree = ast.parse(src.read_bytes())
        tree.body = [n for n in tree.body if getattr(n, "name", "") == "triton_qfa_sigmoid_mul"]
        direct, general = MagicMock(), MagicMock()
        cores = 56
        env = dict(_HEAD_DIM=256, _INT32_LIMIT=2**31, torch=SimpleNamespace(bfloat16="bf16"),
                   get_vectorcore_num=lambda: cores, _gate_direct_kernel=direct,
                   _tla_qfa_sigmoid_mul_optimized_kernel=general)
        exec(compile(tree, str(src), "exec"), env)
        for n in [*range(1, cores * 4 + 2), 1024, 1792, 1793, 65536, 131071, 131072]:
            direct.reset_mock()
            general.reset_mock()
            size = n * 256
            x = SimpleNamespace(ndim=3, shape=(n, 1, 256), dtype="bf16", device="npu",
                                is_contiguous=lambda: True, numel=lambda: size)
            g = SimpleNamespace(shape=(n, 256), dtype=x.dtype, device=x.device, is_contiguous=x.is_contiguous)
            out = SimpleNamespace(**vars(x))
            self.assertIs(env["triton_qfa_sigmoid_mul"](x, g, out), out)
            self.assertEqual(direct.__getitem__.call_count + general.__getitem__.call_count, 1)
            if direct.__getitem__.called:
                grid, = direct.__getitem__.call_args.args[0]
                block = direct.__getitem__.return_value.call_args.args[-1]
                self.assertEqual(grid * block, size)
                self.assertTrue(1 <= grid <= cores and block in (256, 512, 1024))
            else:
                general.__getitem__.assert_called_once_with((cores,))
                block, count, single = general.__getitem__.return_value.call_args.args[-3:]
                self.assertEqual(count, cores)
                if single:
                    self.assertGreaterEqual(block * cores, size)
                self.assertEqual(block % 256, 0)
