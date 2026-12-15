#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage:
  bash scripts/train_eval_roll_jepa.sh [epoch ...]

Environment overrides:
  CONFIG_PATH       Default: configs/libero_unfreeze30_roll_jepa.yaml
  PYTHON_BIN        Default: /root/miniconda3/envs/libero/bin/python
  SAVE_DIR          Default: checkpoints
  RUN_NAME          Default: roll_jepa_YYYYMMDD_HHMMSS
  RESUME            Optional JEPA 5 BPTT checkpoint used to resume training
  STOP_EPOCH        Optional early-stop epoch
  MAX_BATCHES       Default: 0 (all batches)
  BATCH_SIZE        Optional override of YAML batch size
  NUM_WORKERS       Optional override of YAML DataLoader worker count
  RECALC_STATS      Default: 0; set to 1 to recompute joint stats
  SKIP_TRAIN        Default: 0; set to 1 for evaluation only
  EVAL_EPOCHS       Default: "36 40 44"
  EVAL_SUITES       Default: all suites from YAML
  NUM_TRIALS        Default: 50 per task
  EVAL_WORKERS      Default: 20 parallel evaluation processes per suite
  EVAL_WORKER_FALLBACK  Default: "15 10"; used only after CUDA OOM
  EVAL_CHUNK_TIMEOUT  Default: 600 seconds per work chunk; 0 disables timeout
  MAX_TASKS         Default: 0 (all tasks in each suite)
  EVAL_MAX_STEPS    Default: 0 (suite-specific maximum)
  ROLLOUT_ROOT      Default: project log/rollout_roll_jepa/<RUN_NAME>
  SAVE_VIDEO        Default: 0; set to 1 to save rollout videos
  SEED              Default: 8
EOF
    exit 0
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export LIBERO_HOME="${LIBERO_HOME:-/root/autodl-tmp/LIBERO-master}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LIBERO_HOME/libero}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/libero/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-configs/libero_unfreeze30_roll_jepa.yaml}"
SAVE_DIR="${SAVE_DIR:-checkpoints}"
RUN_NAME="${RUN_NAME:-roll_jepa_$(date +%Y%m%d_%H%M%S)}"
RESUME="${RESUME:-}"
STOP_EPOCH="${STOP_EPOCH:-}"
MAX_BATCHES="${MAX_BATCHES:-0}"
BATCH_SIZE="${BATCH_SIZE:-}"
NUM_WORKERS="${NUM_WORKERS:-}"
RECALC_STATS="${RECALC_STATS:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
NUM_TRIALS="${NUM_TRIALS:-50}"
EVAL_WORKERS="${EVAL_WORKERS:-20}"
EVAL_WORKER_FALLBACK="${EVAL_WORKER_FALLBACK:-15 10}"
EVAL_CHUNK_TIMEOUT="${EVAL_CHUNK_TIMEOUT:-600}"
MAX_TASKS="${MAX_TASKS:-0}"
EVAL_MAX_STEPS="${EVAL_MAX_STEPS:-0}"
ROLLOUT_ROOT="${ROLLOUT_ROOT:-${PROJECT_ROOT}/log/rollout_roll_jepa/$RUN_NAME}"
SAVE_VIDEO="${SAVE_VIDEO:-0}"
SEED="${SEED:-8}"

if (($#)); then
    EPOCHS=("$@")
else
    read -r -a EPOCHS <<< "${EVAL_EPOCHS:-36 40 44}"
fi
if ((${#EPOCHS[@]} == 0)); then
    echo "No evaluation epochs specified" >&2
    exit 1
fi

RUN_CONFIG="$SAVE_DIR/$RUN_NAME/config_roll_jepa.yaml"
if [[ "$SKIP_TRAIN" == "1" ]]; then
    CONFIG_PATH="$RUN_CONFIG"
fi
read -r -a YAML_SUITES <<< "$("$PYTHON_BIN" -c 'from omegaconf import OmegaConf; import sys; print(" ".join(OmegaConf.load(sys.argv[1]).dataset.task_suites))' "$CONFIG_PATH")"
read -r -a TASK_SUITES <<< "${EVAL_SUITES:-${YAML_SUITES[*]}}"
if ((${#TASK_SUITES[@]} == 0)); then
    echo "No evaluation suites specified" >&2
    exit 1
fi
STATS_ARGS=(--config "$CONFIG_PATH")
if [[ "$RECALC_STATS" != "1" ]]; then
    STATS_ARGS+=(--if-needed)
fi
"$PYTHON_BIN" scripts/calculate_joint_stats_roll_jepa.py "${STATS_ARGS[@]}"

LOG_DIR="$SAVE_DIR/$RUN_NAME/logs_roll_jepa"
mkdir -p "$LOG_DIR"

if [[ "$SKIP_TRAIN" == "0" ]]; then
    TRAIN_CMD=(
        "$PYTHON_BIN" train_roll_jepa.py
        --config "$CONFIG_PATH"
        --save_dir "$SAVE_DIR"
        --run_name "$RUN_NAME"
    )
    [[ -n "$RESUME" ]] && TRAIN_CMD+=(--resume "$RESUME")
    [[ -n "$STOP_EPOCH" ]] && TRAIN_CMD+=(--stop_epoch "$STOP_EPOCH")
    [[ "$MAX_BATCHES" != "0" ]] && TRAIN_CMD+=(--max_batches "$MAX_BATCHES")
    [[ -n "$BATCH_SIZE" ]] && TRAIN_CMD+=(--batch_size "$BATCH_SIZE")
    [[ -n "$NUM_WORKERS" ]] && TRAIN_CMD+=(--num_workers "$NUM_WORKERS")

    echo "Training JEPA 5 BPTT on ${TASK_SUITES[*]} with $CONFIG_PATH; run=$RUN_NAME"
    "${TRAIN_CMD[@]}" 2>&1 | tee "$LOG_DIR/train.log"
fi

if [[ ! -f "$RUN_CONFIG" ]]; then
    echo "Training config not found: $RUN_CONFIG" >&2
    exit 1
fi

read -r -a FALLBACK_WORKER_COUNTS <<< "$EVAL_WORKER_FALLBACK"

for EPOCH in "${EPOCHS[@]}"; do
    if [[ ! "$EPOCH" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid epoch: $EPOCH" >&2
        exit 1
    fi
    CHECKPOINT="$SAVE_DIR/$RUN_NAME/checkpoint_epoch_${EPOCH}.pt"
    if [[ ! -f "$CHECKPOINT" ]]; then
        echo "Checkpoint not found: $CHECKPOINT" >&2
        exit 1
    fi

    for TASK_SUITE in "${TASK_SUITES[@]}"; do
        WORKER_CANDIDATES=("$EVAL_WORKERS")
        for FALLBACK_WORKERS in "${FALLBACK_WORKER_COUNTS[@]}"; do
            ((FALLBACK_WORKERS < EVAL_WORKERS)) && WORKER_CANDIDATES+=("$FALLBACK_WORKERS")
        done
        EVAL_LOG="$LOG_DIR/eval_${TASK_SUITE}_epoch_${EPOCH}.log"
        : > "$EVAL_LOG"
        EVAL_SUCCEEDED=0
        EVAL_STATUS=1
        for WORKER_INDEX in "${!WORKER_CANDIDATES[@]}"; do
            WORKER_COUNT="${WORKER_CANDIDATES[$WORKER_INDEX]}"
            EVAL_CMD=(
                "$PYTHON_BIN" eval_parallel_roll_jepa.py
                --config "$RUN_CONFIG"
                --checkpoint "$CHECKPOINT"
                --task_suite "$TASK_SUITE"
                --num_workers "$WORKER_COUNT"
                --chunk_timeout "$EVAL_CHUNK_TIMEOUT"
                --num_trials "$NUM_TRIALS"
                --max_tasks "$MAX_TASKS"
                --max_steps "$EVAL_MAX_STEPS"
                --seed "$SEED"
                --output_dir "$ROLLOUT_ROOT/$TASK_SUITE/checkpoint_epoch_${EPOCH}"
            )
            [[ "$SAVE_VIDEO" == "0" ]] && EVAL_CMD+=(--no_video)

            echo "Evaluating JEPA 5 BPTT epoch $EPOCH on $TASK_SUITE with $WORKER_COUNT workers"
            set +e
            "${EVAL_CMD[@]}" 2>&1 | tee -a "$EVAL_LOG"
            EVAL_STATUSES=("${PIPESTATUS[@]}")
            set -e
            if ((EVAL_STATUSES[0] == 0 && EVAL_STATUSES[1] == 0)); then
                EVAL_WORKERS="$WORKER_COUNT"
                EVAL_SUCCEEDED=1
                break
            fi
            EVAL_STATUS=$((EVAL_STATUSES[0] != 0 ? EVAL_STATUSES[0] : EVAL_STATUSES[1]))
            OOM_DETECTED=0
            if ((EVAL_STATUSES[0] != 0)) && "$PYTHON_BIN" -c '
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").lower()
markers = ("cuda out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed")
sys.exit(0 if any(marker in text for marker in markers) else 1)
' "$EVAL_LOG"; then
                OOM_DETECTED=1
            fi
            if ((OOM_DETECTED == 0)); then
                exit "$EVAL_STATUS"
            fi
            if ((WORKER_INDEX + 1 < ${#WORKER_CANDIDATES[@]})); then
                echo "CUDA OOM with $WORKER_COUNT workers; retrying with ${WORKER_CANDIDATES[$((WORKER_INDEX + 1))]}"
            fi
        done
        if ((EVAL_SUCCEEDED == 0)); then
            exit "$EVAL_STATUS"
        fi
    done
done

echo "Completed. Logs: $LOG_DIR; results: $ROLLOUT_ROOT"
