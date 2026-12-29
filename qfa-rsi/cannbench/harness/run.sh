#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
python=${EXPERIMENT_PYTHON:-python3}
case "${1:-}" in
    qfa_28504) shift; exec "$python" cannbench/harness/qfa_28504/run.py "$@" ;;
    0) shift; exec "$python" cannbench/harness/check_workspace.py "$@" ;;
    check-source) shift; exec "$python" -m experiments.lib.tla_tuning.source_contracts "$@" ;;
    list) shift; exec "$python" cannbench/harness/tla_portfolio.py "$@" ;;
    timings) shift; exec "$python" -m experiments.lib.tla_tuning.case_timings "$@" ;;
    fixtures) shift; exec "$python" -m experiments.lib.tla_tuning.fixture_storage "$@" ;;
    panel) shift; exec "$python" cannbench/harness/tla_candidate_panel.py "$@" ;;
    pair) shift; exec "$python" cannbench/harness/tla_official_pair.py "$@" ;;
    trial) shift; exec "$python" cannbench/harness/tla_session.py trial "$@" ;;
    check-receipts) shift; exec "$python" cannbench/harness/frozen_diagnostic.py "$@" ;;
    session) shift; exec "$python" cannbench/harness/tla_session.py "$@" ;;
    guard) shift; exec "$python" cannbench/harness/npu_health_guard.py "$@" ;;
    cce-replay) shift; exec "$python" cannbench/harness/cce_replay.py "$@" ;;
    cce-intrinsics) shift; exec "$python" -m experiments.lib.tla_tuning.cce_intrinsics "$@" ;;
    cce-mixed-audit) shift; exec "$python" cannbench/harness/mixed_cce_audit.py "$@" ;;
    cce-reference-schedule) shift; exec "$python" cannbench/harness/reference_schedule.py "$@" ;;
    cce-route-audit)
        shift
        export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD/cannbench/cann-bench/src"
        cd experiments
        exec "$python" -m lib.tla_tuning.cce_capture_diff "$@"
        ;;
    replay-trial) shift; exec "$python" cannbench/harness/replay_trial.py "$@" ;;
    nms-suffix-state) shift; exec "$python" cannbench/harness/nms_suffix_state.py "$@" ;;
    dilation_2d) shift; exec "$python" cannbench/harness/dilation2d_official.py "$@" ;;
    strided_slice) shift; exec "$python" cannbench/harness/strided_slice_official.py "$@" ;;
    *) exec "$python" cannbench/harness/tla_official_pair.py "$@" ;;
esac
