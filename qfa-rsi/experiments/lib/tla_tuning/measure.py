"""Kernel identity and paired CANNBench cold-L2 samples."""

from collections import Counter
from contextlib import contextmanager
import csv
from functools import lru_cache, wraps
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles
from unittest.mock import patch
import warnings

from .source_contracts import compile_feedback


def read_profile_samples(detail, *, isolated_call=False, delimiter_column=None):
    """Read durations and logical launch geometry at each CacheClean boundary."""
    samples, launches = ([[]], [[]]) if isolated_call else ([], [])

    def block_count(value):
        value = (value or "").strip()
        return int(value) if value.isdecimal() else None

    with detail.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = (row.get("Name") or row.get("Type") or "").strip()
            delimiter = name if delimiter_column is None else (row.get(delimiter_column) or "")
            if not isolated_call and "CannBenchCacheClean" in delimiter:
                samples.append([])
                launches.append([])
            elif samples:
                samples[-1].append((name, float(row["Duration(us)"])))
                launches[-1].append((name, block_count(row.get("Block Num")), block_count(row.get("Mix Block Num")),
                                     row.get("Accelerator Core") or None))
    return samples, launches


def launch_geometry_by_plan(sequence, launches):
    """Record geometry separately from timing and retain every observed sequence."""
    geometry = {}
    for (plan, _), step in zip(sequence, launches, strict=True):
        counts = geometry.setdefault(plan, {})
        route = tuple(step)
        counts[route] = counts.get(route, 0) + 1
    return {
        plan: [{"invocations": count, "stages": [
            {"name": name, "blocks": blocks, "mixed_blocks": mixed_blocks, "core_kind": kind}
            for name, blocks, mixed_blocks, kind in route
        ]} for route, count in counts.items()]
        for plan, counts in geometry.items()
    }


def verify_launch_blocks(geometry, expected_blocks):
    """Check the submitted block count when a manual schedule requires it."""
    for plan, expected in expected_blocks.items():
        expected = tuple(expected)
        observed = [tuple(stage["blocks"] for stage in row["stages"]) for row in geometry.get(plan, ())]
        if not observed or any(blocks != expected for blocks in observed):
            raise ValueError(f"{plan}: expected submitted block counts {expected}, observed {observed}")


def _timing_receipt(binary, metadata, _kernel, _args, kwargs):
    grid = kwargs["grid"]
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3:
        return None
    if any(type(axis) is not int or axis < 1 for axis in grid) or not metadata.get("kernel_name"):
        return None
    launch = binary, metadata["kernel_name"], tuple(grid) + (1,) * (3 - len(grid))
    cap = metadata.get("timing_physical_block_cap")
    return (*launch, cap) if cap is not None and math.prod(grid) > cap else launch


def _plain_auto_map_block_cap(compiled):
    """Read the actual Ascend launcher's cap for grids without other transforms."""
    spec = getattr(getattr(compiled, "_run", None), "launch_spec", None)
    if spec is None:
        return None
    try:
        from triton.backends.ascend.launcher import ATOMIC_REMOVE, AUTO_MAP, IAT, PTSM
    except ImportError:
        return None
    if (spec.flags & AUTO_MAP and not spec.flags & (ATOMIC_REMOVE | IAT | PTSM)
            and spec.coalesce_factor <= 1 and not getattr(spec, "grid_contract_version", 0)
            and spec.physical_blocks > 0):
        return spec.physical_blocks
    return None


def join_timing_launches(receipts, profile, *, samples=None):
    """Match the measured TLA submissions to the profiler by name, grid and order."""
    if not receipts or any(receipt is None for receipt in receipts):
        return {"status": "missing_receipt", "receipts": receipts}
    names = {receipt[1] for receipt in receipts}
    observed = [(i, stage) for i, stage in enumerate(profile) if stage[0] in names]
    expected = [(name, physical[0] if physical else math.prod(grid)) for _, name, grid, *physical in receipts]
    if expected != [(name, blocks) for _, (name, blocks, _, _) in observed]:
        return {"status": "profiler_mismatch", "receipts": receipts, "profile": profile}
    stages = []
    for (binary, name, grid, *physical), (index, (_, _, mixed, kind)) in zip(receipts, observed, strict=True):
        stage = {"binary_sha256": binary, "name": name, "grid": grid, "profiler_stage_index": index}
        if physical:
            stage["physical_blocks"] = physical[0]
        if mixed is not None:
            stage["mixed_blocks"] = mixed
        if kind is not None:
            stage["core_kind"] = kind
        if samples is not None and index < len(samples):
            sampled_name, duration = samples[index]
            if sampled_name == name and 0 < duration < math.inf:
                stage["duration_us"] = duration
        stages.append(stage)
    return {"status": "matched", "stages": stages}


def _timing_launches_by_plan(sequence, submissions, profiles):
    routes = {}
    for (plan, _), submitted, profile in zip(sequence, submissions, profiles, strict=True):
        routes.setdefault(plan, Counter())[(submitted, tuple(profile))] += 1
    return {
        plan: [dict(invocations=count, **join_timing_launches(submitted, profile))
               for (submitted, profile), count in signatures.items()]
        for plan, signatures in routes.items()
    }


def record_launches(describe=None):
    """Return a receipt list populated by the normal Triton JIT entry point."""
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.jit import JITFunction

    original = JITFunction.run
    receipts = []

    @lru_cache(maxsize=None)
    def identity(kernel):
        return hashlib.sha256(kernel.asm["npubin"]).hexdigest()

    block_cap = lru_cache(maxsize=None)(_plain_auto_map_block_cap)

    def record(fn, *args, **kwargs):
        compiled = original(fn, *args, **kwargs)
        if compiled is not None and len(receipts) < 2048:
            if describe is None:
                receipts.append((identity(compiled), tuple(kwargs["grid"])))
            elif not kwargs.get("warmup"):
                receipt = None
                if type(compiled) is CompiledKernel:
                    metadata = compiled.packed_metadata
                    if describe is _timing_receipt:
                        metadata = dict(metadata, timing_physical_block_cap=block_cap(compiled))
                    receipt = describe(identity(compiled), metadata, fn, args, kwargs)
                receipts.append(receipt)
        return compiled

    JITFunction.run = record
    return receipts, lambda: setattr(JITFunction, "run", original)


def _observe_restored_timing(profiler, candidate, run):
    """Observe the candidate and each validated capture without changing its result."""
    receipts, resume = record_launches(_timing_receipt)
    parse = profiler._parse_restored_step
    submitted = ()
    routes = []

    def invoke(*call_args, **call_kwargs):
        nonlocal submitted
        receipts.clear()
        output = candidate(*call_args, **call_kwargs)
        submitted = tuple(receipts)
        return output

    def parse_with_receipts(files):
        nonlocal submitted
        result = parse(files)
        try:
            (samples,), (profile,) = read_profile_samples(Path(files.csv_path), isolated_call=True)
            receipt = join_timing_launches(submitted, profile, samples=samples)
        except (OSError, ValueError, KeyError) as error:
            receipt = {"status": "receipt_parse_failed", "error": str(error)}
        routes.append(dict(invocations=1, **receipt))
        submitted = ()
        return result

    try:
        with patch.object(profiler, "_parse_restored_step", side_effect=parse_with_receipts):
            outputs, result = run(invoke)
    finally:
        resume()
    if not result.error_msg:
        measured = [row for row in result.metadata["perf_restore_invocations"] if row["phase"] == "measured"]
        if len(routes) == len(measured):
            for route, row in zip(routes, measured, strict=True):
                route["invocation_index"] = row["index"]
        else:
            routes = [dict(invocations=1, invocation_index=row["index"], status="receipt_count_mismatch")
                      for row in measured]
    return outputs, result, routes


def profile_restored_with_receipts(profiler, case_id, candidate, *args, **kwargs):
    _, result, routes = _observe_restored_timing(
        profiler, candidate, lambda invoke: profiler.run_profiled(case_id, invoke, *args, **kwargs))
    return result, routes


def _save_official_timing_receipts(path, rows):
    try:
        with Path(path).open("a") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
    except OSError as error:
        warnings.warn(f"Could not save TLA timing receipts: {error}", RuntimeWarning)


def install_official_restored_receipts(path):
    """Add sidecar receipts in the candidate worker that loads the staged wheel."""
    from kernel_eval.eval.perf_eval import PerfEvaluator

    original = PerfEvaluator._run_restored_profiled
    if getattr(original, "_tla_receipt_path", None) == path:
        return

    @wraps(original)
    def observed(profiler, case_id, candidate, args, kwargs, **options):
        outputs, result, routes = _observe_restored_timing(
            profiler, candidate,
            lambda invoke: original(profiler, case_id, invoke, args, kwargs, **options))
        row = {"case_id": case_id, "elapsed_us": result.elapsed_us, "error": result.error_msg,
               "timing_launches": routes}
        _save_official_timing_receipts(path, (row,))
        return outputs, result

    observed._tla_receipt_path = path
    PerfEvaluator._run_restored_profiled = observed


def _observe_batch_timing(profiler, cases, run):
    submissions, durations, launches = [], [], []
    profile, locate = profiler._profile_batch, profiler._locate_prof_files
    measured, per_case, failure = range(0), 0, None

    def capture_profile(fns, folder, warmup, repeat):
        nonlocal measured, per_case
        per_case = warmup + repeat
        measured = range(warmup, per_case)
        receipts, resume = record_launches(_timing_receipt)

        def wrap(fn):
            @wraps(fn)
            def invoke():
                receipts.clear()
                value = fn()
                submissions.append(tuple(receipts))
                return value

            for name in ("prepare", "release"):
                callback = getattr(fn, name, None)
                if callable(callback):
                    setattr(invoke, name, callback)
            return invoke

        try:
            return profile([wrap(fn) for fn in fns], folder, warmup, repeat)
        finally:
            resume()

    def capture_detail(folder):
        nonlocal durations, launches, failure
        files = locate(folder)
        if files.csv_path:
            try:
                durations, launches = read_profile_samples(Path(files.csv_path), delimiter_column="Type")
            except (OSError, ValueError, KeyError) as error:
                failure = {"status": "receipt_parse_failed", "error": str(error)}
        return files

    with patch.object(profiler, "_profile_batch", side_effect=capture_profile), \
            patch.object(profiler, "_locate_prof_files", side_effect=capture_detail):
        results = run()
    if failure is None and not len(submissions) == len(launches) == len(cases) * per_case:
        failure = {"status": "receipt_count_mismatch"}
    rows = []
    for case_index, (case_id, _) in enumerate(cases):
        result = results[case_id]
        routes = []
        if not result.error_msg:
            for step in measured:
                index = case_index * per_case + step
                route = failure if failure is not None else join_timing_launches(
                    submissions[index], launches[index], samples=durations[index])
                routes.append(dict(invocations=1, invocation_index=step, **route))
        rows.append({"case_id": case_id, "elapsed_us": result.elapsed_us, "error": result.error_msg,
                     "timing_launches": routes})
    return results, rows


def _observe_case_timing(profiler, run):
    """Observe the last attempt of ordinary per-case profiling, including batch fallback."""
    profile, locate = profiler._profile, profiler._locate_prof_files
    submissions, durations, launches, measured = [], [], [], range(0)
    failure = None

    def capture_profile(fn, folder, warmup, repeat, *args, **options):
        nonlocal submissions, durations, launches, measured, failure
        submissions, durations, launches, measured = [], [], [], range(warmup, warmup + repeat)
        failure = None
        receipts, resume = record_launches(_timing_receipt)

        @wraps(fn)
        def invoke():
            receipts.clear()
            value = fn()
            submissions.append(tuple(receipts))
            return value

        try:
            profile(invoke, folder, warmup, repeat, *args, **options)
        finally:
            resume()
        # The evaluator's unprofiled preflight precedes warmup and has no CSV row.
        if len(submissions) != warmup + repeat + int(options.get("run_preflight", True)):
            failure = {"status": "receipt_count_mismatch"}

    def capture_detail(folder):
        nonlocal durations, launches, failure
        files = locate(folder)
        if files.csv_path:
            try:
                durations, launches = read_profile_samples(Path(files.csv_path), delimiter_column="Type")
            except (OSError, ValueError, KeyError) as error:
                failure = {"status": "receipt_parse_failed", "error": str(error)}
        return files

    with patch.object(profiler, "_profile", side_effect=capture_profile), \
            patch.object(profiler, "_locate_prof_files", side_effect=capture_detail):
        outputs, result = run()
    if result.error_msg:
        return outputs, result, []
    if failure is None and len(launches) != len(measured):
        failure = {"status": "receipt_count_mismatch"}
    first_submission = len(submissions) - len(measured)
    routes = []
    for index, step in enumerate(measured):
        route = failure if failure is not None else join_timing_launches(
            submissions[first_submission + index], launches[index], samples=durations[index])
        routes.append(dict(invocations=1, invocation_index=step, **route))
    return outputs, result, routes


def install_official_timing_receipts(path):
    from kernel_eval.eval.perf_eval import PerfEvaluator

    batch = PerfEvaluator.run_profiled_batch
    per_case = PerfEvaluator._run_profiled_impl
    if getattr(batch, "_tla_receipt_path", None) == path:
        return

    @wraps(batch)
    def observed_batch(profiler, cases, *args, **kwargs):
        results, rows = _observe_batch_timing(profiler, cases, lambda: batch(profiler, cases, *args, **kwargs))
        _save_official_timing_receipts(path, rows)
        return results

    @wraps(per_case)
    def observed_case(profiler, case_id, candidate, *args, **kwargs):
        outputs, result, routes = _observe_case_timing(
            profiler, lambda: per_case(profiler, case_id, candidate, *args, **kwargs))
        _save_official_timing_receipts(path, ({"case_id": case_id, "elapsed_us": result.elapsed_us,
                                              "error": result.error_msg, "timing_launches": routes},))
        return outputs, result

    observed_batch._tla_receipt_path = path
    PerfEvaluator.run_profiled_batch = observed_batch
    PerfEvaluator._run_profiled_impl = observed_case


@contextmanager
def official_timing_receipts(path, *, restored=False):
    """Apply the official timing observer for one request in a resident process."""
    from kernel_eval.eval.perf_eval import PerfEvaluator

    names = ("run_profiled_batch", "_run_profiled_impl", "_run_restored_profiled")
    methods = {name: getattr(PerfEvaluator, name) for name in names}
    try:
        if restored:
            install_official_restored_receipts(path)
        else:
            install_official_timing_receipts(path)
        yield
    finally:
        for name, method in methods.items():
            setattr(PerfEvaluator, name, method)


def prepare_candidates(calls, verify, *, required=(), compiler_errors=(), invoke_with_identity=None):
    """Gate a candidate panel before timing and retain recoverable failures.

    The caller verifies complete outputs against a common reference and lists
    compiler exception types that are known to occur before device launch.
    Runtime device errors propagate so a poisoned stream cannot contaminate
    later candidates. Required controls must compile and pass verification.
    An optional invocation callback returns (output, equivalence_key). Only
    supply a key when the actual launches, inputs, state and runtime arguments
    make timing interchangeable. None leaves a candidate independently timed.
    """
    required = set(required)
    if required - calls.keys():
        raise ValueError("Required controls must be present in the candidate panel")
    passed, records, equivalent = {}, {}, {}
    for name, call in calls.items():
        try:
            result, identity = (call(), None) if invoke_with_identity is None else invoke_with_identity(name, call)
        except (RuntimeError, *compiler_errors) as error:
            verification_failed = type(error) is RuntimeError and str(error) == "TLA module verification failed"
            if name in required or not (verification_failed or isinstance(error, compiler_errors)):
                raise
            records[name] = {"status": "compile_failed", "message": str(error)}
            if verification_failed:
                records[name]["stage"] = "tla_module_verifier"
            feedback = compile_feedback(error)
            if feedback is not None:
                records[name]["feedback"] = feedback
            continue
        try:
            verify(name, result)
        except AssertionError as error:
            if name in required:
                raise
            records[name] = {"status": "accuracy_failed", "message": str(error)}
            continue
        if identity is not None:
            identical = equivalent.setdefault(identity, name)
            if identical != name and name not in required:
                records[name] = {"status": "equivalent", "same_launch_as": identical}
                continue
        passed[name] = call
        records[name] = {"status": "passed"}
    return passed, records


def _profile_sequence(order, count, interleave, reference):
    if reference is not None:
        control_first = order.index(reference) == 0
        pattern = []
        for name in order:
            if name != reference:
                pair = [(reference, name), (name, name)]
                pattern.extend(pair if control_first else reversed(pair))
        return pattern * count
    if interleave:
        return [(name, None) for name in order] * count
    return [(name, None) for name in order for _ in range(count)]


def _summarize_timings(order, sequence, samples, warmup, reference, interleave):
    by_plan = {name: [] for name in order}
    controls = {name: [] for name in order if name != reference}
    for (name, paired_with), step in zip(sequence, samples, strict=True):
        if name == reference:
            controls[paired_with].append(step[0])
        else:
            by_plan[name].append(step[0])
    if reference is not None:
        by_plan[reference].extend(value for timings in controls.values() for value in timings[warmup:])
    mode = "reference_paired" if reference is not None else "interleaved" if interleave else "blocked"
    for name, timings in by_plan.items():
        latency = timings if name == reference else timings[warmup:]
        result = {"plan": name, "first": sequence[0][0], "median_us": median(latency),
                  "samples_us": latency, "order": mode}
        if reference is not None and name != reference:
            anchors = controls[name][warmup:]
            result["paired_reference_us"] = anchors
            result["paired_reference_over_candidate"] = median(
                a / b for a, b in zip(anchors, latency, strict=True)
            )
        yield result


def _kernel_totals(sequence, samples, expected, learned=None):
    if len(samples) != len(sequence):
        raise ValueError("Expected one profiler step per cache-clean boundary")
    totals = []
    for (name, _), step in zip(sequence, samples, strict=True):
        if not step:
            raise ValueError(f"{name}: no device kernels after CacheClean")
        if name in expected and len(step) != expected[name]:
            raise ValueError(f"{name}: expected {expected[name]} kernels after CacheClean, got {len(step)}")
        if learned is not None:
            signature = tuple(kernel for kernel, _ in step)
            if learned.setdefault(name, signature) != signature:
                raise ValueError(f"{name}: inconsistent device kernel sequence after CacheClean")
        times = [duration for _, duration in step]
        if any(not math.isfinite(value) or value < 0 for value in times) or sum(times) <= 0:
            raise ValueError(f"{name}: invalid device kernel duration")
        totals.append([sum(times)])
    return totals


def kernel_stage_timings(sequence, samples, warmup):
    """Summarize each launch position after dropping each pair's own warmup."""
    grouped = {}
    for pair, step in zip(sequence, samples, strict=True):
        grouped.setdefault(pair, []).append(step)
    by_plan = {}
    for (name, _), steps in grouped.items():
        by_plan.setdefault(name, []).extend(steps[warmup:])
    summaries = {}
    for name, steps in by_plan.items():
        sequences = {tuple(kernel for kernel, _ in step) for step in steps}
        if len(sequences) != 1:
            continue
        kernel_names, = sequences
        summaries[name] = [{"name": kernel, "median_us": median(step[index][1] for step in steps)}
                           for index, kernel in enumerate(kernel_names)]
    return summaries


def object_stage_timings(sequence, samples, routes, warmup, *, include_unbound=False):
    """Aggregate per-call time for stable, matched routes."""
    bindings = {
        plan: {stage["profiler_stage_index"]: (stage["binary_sha256"], stage["name"], tuple(stage["grid"]))
               for stage in alternatives[0]["stages"]}
        for plan, alternatives in routes.items()
        if len(alternatives) == 1 and alternatives[0]["status"] == "matched"
    }
    counts = {}
    seen = Counter()
    totals = {}
    for pair, step in zip(sequence, samples, strict=True):
        seen[pair] += 1
        plan, _ = pair
        if seen[pair] <= warmup or plan not in bindings:
            continue
        by_object = totals.setdefault(plan, {})
        call = Counter()
        bound = bindings[plan]
        for index, key in bound.items():
            if not 0 <= index < len(step) or step[index][0] != key[1]:
                raise ValueError(f"{plan}: profiler stage does not match the executed object")
            call[key] += step[index][1]
        if include_unbound:
            for index, (name, duration) in enumerate(step):
                if index not in bound:
                    call[(None, name, None)] += duration
        if plan not in counts:
            count = counts[plan] = Counter(bound.values())
            if include_unbound:
                count.update((None, name, None) for index, (name, _) in enumerate(step) if index not in bound)
        for key, duration in call.items():
            by_object.setdefault(key, []).append(duration)

    return {
        plan: [dict(binary_sha256=key[0], name=key[1], grid=key[2], samples=len(durations),
                    launches_per_invocation=counts[plan][key],
                    median_us=median(durations))
               for key, durations in sorted(objects.items(), key=lambda item: median(item[1]), reverse=True)]
        for plan, objects in totals.items()
    }


def paired_stability(rows):
    """Compare the reference used beside each candidate in both execution orders."""
    evidence = {}
    for row in rows:
        if "paired_reference_us" in row:
            evidence.setdefault(row["plan"], []).append(row)
    summaries = {}
    for name, sample_rows in evidence.items():
        centers = [median(row["paired_reference_us"]) for row in sample_rows]
        ratios = [row["paired_reference_over_candidate"] for row in sample_rows]
        spreads = []
        for row in sample_rows:
            timings = row["paired_reference_us"]
            if len(timings) > 1:
                deciles = quantiles(timings, n=10, method="inclusive")
                spreads.append(deciles[-1] / deciles[0])
            else:
                spreads.append(1.0)
        summaries[name] = {
            "reference_median_us_by_order": centers,
            "reference_p90_over_p10_by_order": spreads,
            "reference_median_span": max(centers) / min(centers),
            "reference_over_candidate_by_order": ratios,
            "parity_changes_with_order": min(ratios) < 1.0 <= max(ratios),
        }
    return summaries


def profile_calls(output, calls, repeat, warmup=10, *, interleave=False, reference=None,
                  kernel_counts=None, learn_kernel_counts=False, expected_launch_blocks=None,
                  both_orders=True, capture_tla_launches=False, summary_export=False):
    """Measure each call after its own CacheClean, in both execution orders.

    Interleaving spaces adjacent variants by one invocation instead of one
    measurement block. Keep the per-variant warmup count and every sample.
    With a reference, run a separate adjacent reference call for each candidate
    and retain the reference times and ratio from those exact pairs.
    Kernel counts default to one. For plans with a fixed multi-kernel path,
    supply their counts. For exploratory cases with several reference paths,
    learn_kernel_counts requires each plan to retain the same nonempty kernel
    sequence across both measurement orders. Sum durations for each invocation.
    Manual decompositions can supply the expected submitted block counts by plan,
    in device launch order. The profiler must observe the specified counts.
    Optional TLA launch capture matches submissions to each CacheClean step.
    Summary export keeps kernel details for the same sample and launch checks.
    """
    from kernel_eval.config import Config
    from kernel_eval.eval.perf_eval import PerfEvaluator

    if not calls or repeat < 1 or warmup < 0:
        raise ValueError("Expected candidates, positive repeat and nonnegative warmup")
    if reference is not None and (reference not in calls or len(calls) < 2 or not interleave):
        raise ValueError("Paired timing needs interleaving, a named reference and another candidate")
    expected = {} if learn_kernel_counts else dict.fromkeys(calls, 1)
    learned = {} if learn_kernel_counts else None
    if kernel_counts is not None:
        if set(kernel_counts) - set(calls) or any(type(count) is not int or count < 1
                                                  for count in kernel_counts.values()):
            raise ValueError("Specify positive kernel counts for known candidate names")
        expected.update(kernel_counts)
    if expected_launch_blocks is not None and (
            set(expected_launch_blocks) - set(calls)
            or any(not blocks or any(type(count) is not int or count < 1 for count in blocks)
                   for blocks in expected_launch_blocks.values())):
        raise ValueError("Specify positive launch block counts for known candidate names")
    orders = [list(calls)]
    if both_orders:
        orders.append(list(reversed(calls)))
    if reference is not None:
        # Place the reference at opposite ends so both pair directions run
        # even if the caller placed it between candidates in its mapping.
        for i, order in enumerate(orders):
            order.remove(reference)
            order.insert(0 if i == 0 else len(order), reference)
    profiler = PerfEvaluator(Config(reports_dir=str(output), profiler_sync_export=summary_export,
                                    profiler_summary_export=summary_export,
                                    perf_restore_inputs=not summary_export))
    profiler._prepare_warmup_tensors()
    results = []
    for index, order in enumerate(orders):
        profiler._boost_freq_and_clear_cache()
        name = "profile-" + order[0] + "-first"
        if index and order[0] == orders[0][0]:
            name += "-reverse"
        directory = output / name
        directory.mkdir()
        sequence = _profile_sequence(order, repeat + warmup, interleave, reference)
        position = 0
        last = None
        submissions = []
        receipts, resume = record_launches(_timing_receipt) if capture_tla_launches else (None, None)

        def invoke():
            nonlocal position, last
            if position:
                if receipts is not None:
                    receipts.clear()
                last = calls[sequence[position - 1][0]]()
                if receipts is not None:
                    submissions.append(tuple(receipts))
            position += 1

        try:
            profiler._profile(invoke, str(directory), warmup=0, repeat=len(sequence))
        finally:
            if resume is not None:
                resume()
        assert position == 1 + len(sequence)
        detail, = directory.rglob("kernel_details.csv")
        samples, launches = read_profile_samples(detail)
        totals = _kernel_totals(sequence, samples, expected, learned)
        stages = kernel_stage_timings(sequence, samples, warmup)
        geometry = launch_geometry_by_plan(sequence, launches)
        submitted_routes = _timing_launches_by_plan(sequence, submissions, launches) if capture_tla_launches else {}
        object_timings = (object_stage_timings(sequence, samples, submitted_routes, warmup, include_unbound=True)
                          if capture_tla_launches else {})
        if expected_launch_blocks is not None:
            verify_launch_blocks(geometry, expected_launch_blocks)
        kernel_names = {plan: set() for plan in order}
        for (plan, _), step in zip(sequence, samples, strict=True):
            kernel_names[plan].update(name for name, _ in step)
        for row in _summarize_timings(order, sequence, totals, warmup, reference, interleave):
            name = row["plan"]
            row["kernels_per_invocation"] = len(learned[name]) if learned is not None else expected[name]
            row["profiled_kernel_names"] = sorted(kernel_names[name])
            row["profiled_launch_geometry"] = geometry[name]
            if name in submitted_routes:
                row["timing_launches"] = submitted_routes[name]
            if name in stages:
                row["kernel_stage_medians_us"] = stages[name]
            if name in object_timings:
                row["compiled_object_medians_us"] = [s for s in object_timings[name] if s["binary_sha256"] is not None]
                row["unattributed_kernel_medians_us"] = [
                    {k: v for k, v in s.items() if k not in ("binary_sha256", "grid")}
                    for s in object_timings[name] if s["binary_sha256"] is None
                ]
            results.append(row)
    if reference is not None:
        (output / "paired-stability.json").write_text(json.dumps(paired_stability(results), indent=2) + "\n")
    return results
