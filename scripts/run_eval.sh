#!/bin/bash
# Evaluation pipeline, fully config-driven (lpu3dnet/eval/config.yaml).
#
# Every phase is idempotent (skips (CT, vol_dim) pairs whose outputs exist), so
# re-running only fills in missing pieces.
#
#   bash scripts/run_eval.sh              # everything
#   bash scripts/run_eval.sh generate     # one phase: gt | lookup | generate | simulate | two_point | ck | report
#
# Environment (see .env.example): DATA_ROOT, CKPT_ROOT, RESULTS_ROOT,
# PY_PNM_OLD (training/generation/PNM env), PY_PNM_NEW (two-point env).
#
# Phases:
#   gt         GT target volumes cropped from the raw scans
#   lookup     porosity -> token lookup table (stitched-arm dependency)
#   generate   volume generation, sequential per arm (GPU)
#   simulate   PNM simulations, parallel over (arm x CT x vol_dim) (CPU, hours)
#   two_point  two-point correlations (PY_PNM_NEW)
#   ck         Carman-Kozeny benchmark on GT 64^3 cubes
#   report     summary tables

set -e
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a

PY_OLD=${PY_PNM_OLD:-python}
PY_NEW=${PY_PNM_NEW:-python}
PHASE=${1:-all}

LOGS_DIR=$($PY_OLD -m lpu3dnet.eval.exp_config --get paths.shared)/../logs
mkdir -p "$LOGS_DIR"
EXPERIMENTS=$($PY_OLD -m lpu3dnet.eval.exp_config --list generated)
CT_INDICES=$($PY_OLD -c "from lpu3dnet.eval import exp_config as ec; print(' '.join(map(str, ec.ct_indices())))")
VOL_DIMS=$($PY_OLD -c "from lpu3dnet.eval import exp_config as ec; print(' '.join(map(str, ec.vol_dims())))")

# PNM simulation is the bottleneck (minutes per 576^3 volume, CPU only). Fan out
# over (arm x CT x vol_dim); each job writes its own pickle. The cap is set by
# memory: a 576^3 extraction peaks at roughly 13 GB RSS.
MAX_JOBS=${MAX_JOBS:-4}

run() { [ "$PHASE" = all ] || [ "$PHASE" = "$1" ]; }

echo "== evaluation pipeline $(date '+%Y-%m-%d %H:%M:%S') =="
echo "arms: $EXPERIMENTS" | tr '\n' ' '; echo

if run gt; then
    echo "[gt] GT target volumes"
    $PY_OLD -m lpu3dnet.eval.generation.build_gt_samples > "$LOGS_DIR/build_gt_samples.log" 2>&1
fi

if run lookup; then
    echo "[lookup] porosity lookup table"
    $PY_OLD -m lpu3dnet.eval.generation.build_porosity_lookup > "$LOGS_DIR/porosity_lookup.log" 2>&1
fi

if run generate; then
    echo "[generate] volume generation"
    for EXP in $EXPERIMENTS; do
        echo "  $EXP"
        $PY_OLD -m lpu3dnet.eval.generation.generate --experiment "$EXP" > "$LOGS_DIR/generate_${EXP}.log" 2>&1
    done
fi

if run simulate; then
    echo "[simulate] PNM simulations (up to $MAX_JOBS concurrent)"
    FAIL=0
    for EXP in GT $EXPERIMENTS; do
        for CT in $CT_INDICES; do
            for VD in $VOL_DIMS; do
                while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n 2>/dev/null || true; done
                echo "  $EXP ct=$CT vol_dim=$VD"
                $PY_OLD -m lpu3dnet.eval.simulation.run_simulation --experiment "$EXP" --ct "$CT" --vol-dim "$VD" \
                    > "$LOGS_DIR/simulation_${EXP}_ct${CT}_vol${VD}.log" 2>&1 &
            done
        done
    done
    wait || FAIL=1
    [ "$FAIL" -eq 0 ] || { echo "  ERROR: a simulation failed -- see $LOGS_DIR/simulation_*.log"; exit 1; }
fi

if run two_point; then
    echo "[two_point] two-point correlations"
    for EXP in GT $EXPERIMENTS; do
        echo "  $EXP"
        $PY_NEW -m lpu3dnet.eval.two_point.run_two_pt --experiment "$EXP" > "$LOGS_DIR/two_pt_${EXP}.log" 2>&1
    done
fi

if run ck; then
    echo "[ck] Carman-Kozeny benchmark"
    $PY_OLD -m lpu3dnet.eval.ck.build_phi_frame   > "$LOGS_DIR/ck_build_phi_frame.log" 2>&1
    $PY_OLD -m lpu3dnet.eval.ck.simulate_gt_cubes > "$LOGS_DIR/ck_simulate_gt_cubes.log" 2>&1
    $PY_OLD -m lpu3dnet.eval.ck.fit_ck            > "$LOGS_DIR/ck_fit.log" 2>&1
    $PY_OLD -m lpu3dnet.eval.ck.predict_ck        > "$LOGS_DIR/ck_predict.log" 2>&1
fi

if run report; then
    echo "[report] summary tables"
    $PY_OLD -m lpu3dnet.eval.report_run_summary
    $PY_OLD -m lpu3dnet.eval.report_ablation
fi

echo "== done $(date '+%Y-%m-%d %H:%M:%S') =="
