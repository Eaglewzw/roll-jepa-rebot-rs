import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts/train_eval_roll_jepa.sh"
SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
EPOCHS = (36, 40, 44)
EXPERIMENTS = (
    ("cnn2_unfreeze20_lr5e-5_s8", "configs/libero_unfreeze20_lr5e-5_roll_jepa.yaml"),
    ("cnn2_unfreeze30_s8", "configs/libero_unfreeze30_roll_jepa.yaml"),
    ("cnn2_frozen_s8", "configs/libero_frozen_roll_jepa.yaml"),
)
STATUS_PATH = PROJECT_ROOT / "checkpoints/cnn_unfreeze_ablation_status.json"
RESULTS_PATH = PROJECT_ROOT / "checkpoints/cnn_unfreeze_ablation_results.json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def update_status(stage, **values):
    write_json(STATUS_PATH, {
        "stage": stage,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        **values,
    })


def result_path(run_name, suite, epoch):
    return (
        PROJECT_ROOT.parent / "log/rollout_roll_jepa"
        / run_name / suite / f"checkpoint_epoch_{epoch}" / "success_rates.json"
    )


def run_complete(run_name):
    try:
        for suite in SUITES:
            for epoch in EPOCHS:
                result = json.loads(result_path(run_name, suite, epoch).read_text(encoding="utf-8"))
                if not result.get("complete") or result.get("total_episodes") != 500:
                    return False
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return True


def collect_run(run_name):
    records = []
    for epoch in EPOCHS:
        suite_results = {}
        for suite in SUITES:
            result = json.loads(result_path(run_name, suite, epoch).read_text(encoding="utf-8"))
            if not result.get("complete") or result.get("total_episodes") != 500:
                raise RuntimeError(f"Incomplete evaluation: {result_path(run_name, suite, epoch)}")
            suite_results[suite] = {
                "successes": result["total_successes"],
                "episodes": result["total_episodes"],
                "success_rate": result["success_rate"],
            }
        successes = sum(item["successes"] for item in suite_results.values())
        episodes = sum(item["episodes"] for item in suite_results.values())
        records.append({
            "run_name": run_name,
            "epoch": epoch,
            "total_successes": successes,
            "total_episodes": episodes,
            "success_rate": successes / episodes,
            "suites": suite_results,
        })
    return records


def experiment_environment(run_name, config_path):
    environment = os.environ.copy()
    environment.update({
        "CONFIG_PATH": str(config_path),
        "RUN_NAME": run_name,
        "SEED": "8",
        "EVAL_EPOCHS": "36 40 44",
        "NUM_TRIALS": "50",
        "EVAL_WORKERS": "20",
        "SAVE_VIDEO": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ROLLOUT_ROOT": str(PROJECT_ROOT.parent / "log/rollout_roll_jepa" / run_name),
        "LIBERO_HOME": "/root/autodl-tmp/LIBERO-master",
        "LIBERO_CONFIG_PATH": "/root/autodl-tmp/LIBERO-master/libero",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    })
    run_dir = PROJECT_ROOT / "checkpoints" / run_name
    if (run_dir / "checkpoint_epoch_45.pt").is_file():
        environment["SKIP_TRAIN"] = "1"
    elif run_dir.is_dir():
        checkpoints = []
        for path in run_dir.glob("checkpoint_epoch_*.pt"):
            try:
                checkpoints.append((int(path.stem.rsplit("_", 1)[1]), path))
            except ValueError:
                pass
        if checkpoints:
            environment["RESUME"] = str(max(checkpoints)[1])
    return environment


def run_experiment(run_name, config_path):
    if run_complete(run_name):
        print(f"Skipping completed experiment {run_name}", flush=True)
        return
    update_status("training_and_evaluating", experiment=run_name, config=str(config_path))
    log_path = PROJECT_ROOT / f"{run_name}.log"
    print(f"Starting {run_name}; log={log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} {run_name} ===\n")
        log.flush()
        subprocess.run(
            ["bash", str(TRAIN_SCRIPT)], cwd=PROJECT_ROOT,
            env=experiment_environment(run_name, config_path),
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    if not run_complete(run_name):
        raise RuntimeError(f"Experiment {run_name} exited without all 12 evaluation results")
    best = max(collect_run(run_name), key=lambda item: (item["success_rate"], item["epoch"]))
    print(f"Completed {run_name}: best epoch={best['epoch']}, success_rate={best['success_rate']:.4%}", flush=True)


def main():
    try:
        all_records = []
        for run_name, relative_config in EXPERIMENTS:
            run_experiment(run_name, PROJECT_ROOT / relative_config)
            all_records.extend(collect_run(run_name))
        best_by_run = {}
        for record in all_records:
            current = best_by_run.get(record["run_name"])
            if current is None or (record["success_rate"], record["epoch"]) > (current["success_rate"], current["epoch"]):
                best_by_run[record["run_name"]] = record
        write_json(RESULTS_PATH, {"best_by_run": best_by_run, "all_checkpoints": all_records})
        update_status("completed", results=str(RESULTS_PATH))
        print(f"All CNN ablations completed; results={RESULTS_PATH}", flush=True)
    except Exception as error:
        update_status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
