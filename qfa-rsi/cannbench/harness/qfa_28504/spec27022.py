"""Local shapes from vllm-ascend PR 27022. No TP collective is timed."""
SHA = "8e056b3eea9c1bf6b943963eed10164c7986b759"
TEST = (1, 7, 17, 128)
SENSITIVITY = (128, 192, 256, 512, 1024, 2048, 4096, 6656, 16384, 32768)
TP2 = tuple(sorted(set(TEST + SENSITIVITY + (12800,))))
# Include matching TP1 lengths for comparison; only TEST was in the TP1 test matrix.
CASES = {"tp2": [(t, 8, 1, False) for t in TP2],
         "tp1": [(t, 16, 2, False) for t in TP2]}
CASES["pr27022"] = CASES["tp2"] + CASES["tp1"]


def stage_for_probe(source):
    """Change only the two wrapper guards, leaving the kernels untouched."""
    changes = (("MIN_PREFILL_TOKENS = 1024", "MIN_PREFILL_TOKENS = 1"),
               ("(8, 2), (16, 1)", "(8, 2), (16, 1), (16, 2)"))
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f"Unexpected operator wrapper: {before}")
        source = source.replace(before, after)
    return source


def slots27022(n, torch):
    slots = torch.arange(n, dtype=torch.int32) + 1023
    if n in TEST and n > 1:
        slots[-1] = -1
    return slots
