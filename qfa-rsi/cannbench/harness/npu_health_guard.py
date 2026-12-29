#!/usr/bin/env python3
"""Stop one experiment process tree when the selected NPU reports a fault."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def healthy(device, log):
    try:
        result = subprocess.run(["npu-smi", "info", "-t", "health", "-i", str(device)],
                                text=True, capture_output=True, timeout=5)
        output = result.stdout + result.stderr
        ok = (result.returncode == 0
              and re.search(r"^\s*Health Status\s*:\s*OK\s*$", output, re.M)
              and re.search(r"^\s*Error Code\s*:\s*NA\s*$", output, re.M))
    except (OSError, subprocess.TimeoutExpired) as error:
        ok, output = False, f"NPU {device} health query failed: {error}"
    observed = datetime.now(timezone.utc).isoformat()
    with log.open("a") as stream:
        print(observed, output.strip(), file=stream)
    if not ok:
        print(observed, output.strip(), file=sys.stderr, flush=True)
    return bool(ok)


def process_groups(root):
    children = {}
    groups = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            _, parent, group, *_ = path.read_text().rsplit(")", 1)[1].split()
        except (OSError, ValueError, IndexError):
            continue
        pid = int(path.parent.name)
        children.setdefault(int(parent), []).append(pid)
        groups[pid] = int(group)
    owned = {root}
    pending = [root]
    while pending:
        pid = pending.pop()
        if pid in groups:
            owned.add(groups[pid])
        pending.extend(children.get(pid, ()))
    owned.discard(os.getpgrp())
    return owned


def stop(process):
    # Evaluator workers can start their own sessions.
    groups = process_groups(process.pid)
    for signum in (signal.SIGTERM, signal.SIGKILL):
        for group in groups:
            try:
                os.killpg(group, signum)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    process.wait()


def run(command, device, log, timeout, *, cancelled=None):
    if not healthy(device, log):
        return 71
    if cancelled and cancelled():
        return 128 + signal.SIGTERM
    deadline = time.monotonic() + timeout
    process = subprocess.Popen(command, start_new_session=True)
    try:
        while process.poll() is None:
            if not healthy(device, log):
                stop(process)
                return 71
            if cancelled and cancelled():
                print("Experiment cancelled.", file=sys.stderr, flush=True)
                return 128 + signal.SIGTERM
            if time.monotonic() >= deadline:
                print("Experiment deadline exceeded.", file=sys.stderr, flush=True)
                stop(process)
                return 72
            time.sleep(2)
    finally:
        if process.poll() is None:
            stop(process)
    return process.returncode if healthy(device, log) else 71


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.device < 0 or not math.isfinite(args.timeout) or args.timeout <= 0 or not command:
        parser.error("Provide a nonnegative device, positive timeout and an experiment command")
    terminated = False

    def request_stop(_signum, _frame):
        nonlocal terminated
        terminated = True

    signal.signal(signal.SIGTERM, request_stop)
    return run(command, args.device, args.log, args.timeout, cancelled=lambda: terminated)


if __name__ == "__main__":
    raise SystemExit(main())
