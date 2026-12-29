"""Opt-in, kernel-local Ascend 950 TLA experiment. Does not patch the installed wheel."""
import re
from triton.language.extra.tla import _backend
from triton.compiler import compiler


def annotate_mx(text):
    # Same rank-0 memref and initial value as GraphSyncSolver::insertPingPongSignal.
    # Both calls must share this state. The TLA kernel already primes and drains
    # M -> MTE1 events 0 and 1, as required by LocalMmadMx.
    if "ping_pong_signal" in text:
        raise ValueError("The compiler already manages the L0 selector")
    entries = 0
    mmads = 0
    lines = []
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("hivm.hir.mmadmxL1 "):
            if not entries or " outs(" not in line or "hivm.address_space<cc>" not in line:
                raise ValueError("Unexpected MX adapter layout")
            line, count = re.subn(r"( outs\([^\n]*?#hivm\.address_space<cc>>\))",
                                  r"\1 ping_pong_signal(%qfa_l0_slot : memref<i32>)", line)
            if count != 1:
                raise ValueError("Expected a single L0C output")
            mmads += 1
        lines.append(line)
        if line.lstrip().startswith("func.func @_paged_gate_cv") and "global_kernel" in line and line.rstrip().endswith("{"):
            entries += 1
            lines.extend(["    %qfa_l0_slot = memref.alloca() {hivm.ping_pong_signal} : memref<i32>\n",
                          "    %qfa_zero = arith.constant 0 : i32\n",
                          "    memref.store %qfa_zero, %qfa_l0_slot[] : memref<i32>\n"])
    if entries != 1 or mmads != 2:
        raise ValueError(f"Expected one kernel with two MX operations, found {entries} and {mmads}")
    return "".join(lines)


class _QFABackend(_backend._TLABackend):
    def add_stages(self, stages, options, language):
        super().add_stages(stages, options, language)
        lower = stages["ttadapter"]

        def with_selector(module, metadata):
            return annotate_mx(lower(module, metadata))
        stages["ttadapter"] = with_selector

    def hash(self):
        return super().hash() + ":qfa-mx-l0-v1"


def compile_mx(src, target=None, options=None, _env_vars=None):
    if hasattr(_backend, "_bind"):
        # Match the per-call backend binding used in the 20261228 wheel.
        compile_one = _backend._bind(compiler._compile, make_backend=_QFABackend)
        return compile_one(src, target=target, options=options, _env_vars=_env_vars)
    return compiler.compile(src, target=target, options=options, _env_vars=_env_vars,
                            _backend_factory=_QFABackend)
