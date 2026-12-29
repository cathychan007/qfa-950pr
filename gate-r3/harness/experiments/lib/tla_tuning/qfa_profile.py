"""Audit one submission per QFA invocation, using the RSI profiler helpers."""
import csv
import math
from statistics import median, quantiles

from . import measure


def describe(binary, metadata, kernel, args, kwargs):
    grid = tuple(kwargs["grid"])
    name = metadata.get("kernel_name") or kernel.__name__
    return binary, name, grid + (1, ) * (3 - len(grid))


def audit(detail, submissions, device, blocks, repeats, control="v3"):
    """Check one card and AB/BA sequence before reporting steady-state latency."""
    with detail.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if {row["Device_id"].strip() for row in rows} != {str(device)}:
        raise ValueError("Profiler device differs from requested card")
    samples, launches = measure.read_profile_samples(detail, isolated_call=True)
    samples, launches = samples[0], launches[0]
    if any(not math.isfinite(us) or us <= 0 for _, us in samples):
        raise ValueError("Expected positive finite kernel durations")
    if len(samples) != len(submissions):
        raise ValueError("Unexpected extra or missing kernel launches")
    joined = measure.join_timing_launches(submissions, launches, samples=samples)
    if joined["status"] != "matched" or any("duration_us" not in s for s in joined["stages"]):
        raise ValueError("JIT receipts and kernel names, grids or times differ")
    if repeats < 4 or repeats % 2:
        raise ValueError("Use an even repeat count >= 4")
    plans = [control, "candidate", "candidate", control] * (repeats // 2)
    if len(plans) != len(samples):
        raise ValueError("Expected one reference and one candidate launch per pair")
    sequence = [(p, None) for p in plans]
    geometry = measure.launch_geometry_by_plan(sequence, [[s] for s in launches])
    measure.verify_launch_blocks(geometry, {control: [blocks], "candidate": [blocks]})
    routes, times = {}, {control: [], "candidate": []}
    for plan, record in zip(plans, joined["stages"], strict=True):
        route = record["binary_sha256"], record["name"]
        if routes.setdefault(plan, route) != route or len(route[0]) != 64:
            raise ValueError("Compiled identity changed during the run")
        times[plan].append(record["duration_us"])
    if routes[control] == routes["candidate"]:
        raise ValueError("Reference and candidate are the same object")
    pairs = []
    for i in (0, 1):
        reference, contender = times[control][i::2], times["candidate"][i::2]
        pairs.append({
            "plan": "candidate",
            "paired_reference_us": reference,
            "paired_reference_over_candidate": median(a / b for a, b in zip(reference, contender, strict=True)),
        })
    stability = measure.paired_stability(pairs)["candidate"]
    baseline, candidate = (median(times[p]) for p in (control, "candidate"))
    return dict({control + "_us": baseline},
                candidate_us=candidate,
                speedup=baseline / candidate,
                p90_us={
                    p: quantiles(t, n=10, method="inclusive")[8]
                    for p, t in times.items()
                },
                stability=stability,
                routes=routes,
                geometry=geometry,
                events=joined["stages"])
