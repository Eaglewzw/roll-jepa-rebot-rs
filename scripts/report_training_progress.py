#!/usr/bin/env python3
"""Parse Roll-JEPA training logs and offline validation metrics, generate plots,
and produce an engineering feasibility assessment report.
"""

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

DEFAULT_GRIPPER_RANGE_DEG = 310.12

DEFAULT_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]

STEP_LINE_RE = re.compile(
    r"epoch=(?P<epoch>\d+)\s+"
    r"step=(?P<step>\d+)\s+"
    r"loss=(?P<loss>[0-9eE.+\-naninfNANINF]+)\s+"
    r"action=(?P<action>[0-9eE.+\-naninfNANINF]+)\s+"
    r"next_action=(?P<next_action>[0-9eE.+\-naninfNANINF]+)\s+"
    r"future_feature=(?P<future_feature>[0-9eE.+\-naninfNANINF]+)\s+"
    r"lr_vision=(?P<lr_vision>[0-9eE.+\-]+)"
    r"(?:\s+lr_action=(?P<lr_action>[0-9eE.+\-]+))?"
    r"(?:\s+lr_future=(?P<lr_future>[0-9eE.+\-]+))?"
)

EPOCH_MEAN_RE = re.compile(
    r"epoch=(?P<epoch>\d+)\s+mean_loss=(?P<mean_loss>[0-9eE.+\-naninfNANINF]+)"
)

UNFREEZE_HEADER_RE = re.compile(r"unfreeze_epoch=(?P<unfreeze_epoch>\d+)")
BACKBONE_FROZEN_RE = re.compile(
    r"epoch=(?P<epoch>\d+)\s+backbone_frozen=(?P<frozen>True|False)"
)
EVAL_FILENAME_EPOCH_RE = re.compile(r"eval_offline_epoch_(\d+)\.json$")


def _safe_float(value: Any) -> Optional[float]:
    try:
        v = float(value)
        return v
    except (TypeError, ValueError):
        return None


def _is_finite(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value)


def _moving_average(values: List[float], window: int = 11) -> List[float]:
    if not values:
        return []
    w = max(1, min(window, len(values)))
    result: List[float] = []
    running = 0.0
    for idx, val in enumerate(values):
        running += val
        if idx >= w:
            running -= values[idx - w]
        denom = min(idx + 1, w)
        result.append(running / denom)
    return result


def parse_train_log(log_path: Optional[Path]) -> Dict[str, Any]:
    """Parse train_roll_jepa.py stdout log."""
    steps: List[Dict[str, Any]] = []
    epoch_means: Dict[int, float] = {}
    unfreeze_epoch: Optional[int] = None
    has_nan_or_inf = False

    if log_path is None or not log_path.exists():
        return {
            "exists": False,
            "steps": steps,
            "epoch_means": [],
            "unfreeze_epoch": None,
            "has_nan_or_inf": False,
        }

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            m_unfreeze = UNFREEZE_HEADER_RE.search(line)
            if m_unfreeze:
                u_ep = int(m_unfreeze.group("unfreeze_epoch"))
                if u_ep > 1:
                    unfreeze_epoch = u_ep

            m_frozen = BACKBONE_FROZEN_RE.search(line)
            if m_frozen and m_frozen.group("frozen") == "False":
                ep = int(m_frozen.group("epoch"))
                if ep > 1 and unfreeze_epoch is None:
                    unfreeze_epoch = ep

            m_step = STEP_LINE_RE.search(line)
            if m_step:
                rec = {
                    "epoch": int(m_step.group("epoch")),
                    "step": int(m_step.group("step")),
                    "loss": _safe_float(m_step.group("loss")),
                    "action": _safe_float(m_step.group("action")),
                    "next_action": _safe_float(m_step.group("next_action")),
                    "future_feature": _safe_float(m_step.group("future_feature")),
                    "lr_vision": _safe_float(m_step.group("lr_vision")),
                    "lr_action": _safe_float(m_step.group("lr_action")),
                    "lr_future": _safe_float(m_step.group("lr_future")),
                }
                for key in ("loss", "action", "next_action", "future_feature"):
                    if not _is_finite(rec[key]):
                        has_nan_or_inf = True
                steps.append(rec)
                continue

            m_epoch = EPOCH_MEAN_RE.search(line)
            if m_epoch:
                ep = int(m_epoch.group("epoch"))
                val = _safe_float(m_epoch.group("mean_loss"))
                if not _is_finite(val):
                    has_nan_or_inf = True
                else:
                    epoch_means[ep] = float(val)

    # Deduplicate/sort by step (keep latest entry in case of resumed logs)
    step_map = {rec["step"]: rec for rec in steps}
    sorted_steps = [step_map[k] for k in sorted(step_map.keys())]
    sorted_epoch_means = [
        {"epoch": ep, "mean_loss": epoch_means[ep]} for ep in sorted(epoch_means.keys())
    ]

    return {
        "exists": True,
        "steps": sorted_steps,
        "epoch_means": sorted_epoch_means,
        "unfreeze_epoch": unfreeze_epoch,
        "has_nan_or_inf": has_nan_or_inf,
    }


def _extract_per_joint_mae(payload: Dict[str, Any]) -> Dict[str, float]:
    """Extract a 7-joint MAE dictionary from flexible offline eval JSON schemas."""
    search_containers: List[Dict[str, Any]] = [payload]
    for sub_key in ("metrics", "overall", "summary", "val", "validation", "mae"):
        sub = payload.get(sub_key)
        if isinstance(sub, dict):
            search_containers.append(sub)

    joint_names = payload.get("joint_names")
    if not (isinstance(joint_names, list) and len(joint_names) == 7):
        joint_names = DEFAULT_JOINT_NAMES

    candidate_keys = (
        "per_joint_chunk_mae_deg",
        "per_joint_step0_mae_deg",
        "per_joint_mae",
        "per_joint_mae_deg",
        "joint_mae",
        "joint_mae_deg",
        "mae_per_joint",
        "mae_per_joint_deg",
        "per_dim_mae",
        "per_joint_error",
    )

    for container in search_containers:
        for key in candidate_keys:
            val = container.get(key)
            if isinstance(val, dict):
                parsed = {}
                for k, v in val.items():
                    fv = _safe_float(v)
                    if _is_finite(fv):
                        parsed[str(k)] = float(fv)
                if parsed:
                    return parsed
            elif isinstance(val, list) and len(val) >= 7:
                parsed = {}
                for name, v in zip(joint_names, val[:7]):
                    fv = _safe_float(v)
                    if _is_finite(fv):
                        parsed[str(name)] = float(fv)
                if parsed:
                    return parsed

    # Fallback: check if joint names appear directly in a container
    for container in search_containers:
        direct = {}
        for name in DEFAULT_JOINT_NAMES:
            if name in container:
                fv = _safe_float(container[name])
                if _is_finite(fv):
                    direct[name] = float(fv)
        if len(direct) >= 6:
            return direct

    return {}


def _extract_scalar(payload: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[float]:
    containers: List[Dict[str, Any]] = [payload]
    for sub_key in ("metrics", "overall", "summary", "val", "validation"):
        sub = payload.get(sub_key)
        if isinstance(sub, dict):
            containers.append(sub)
    for container in containers:
        for key in keys:
            if key in container:
                fv = _safe_float(container[key])
                if _is_finite(fv):
                    return float(fv)
    return None


def parse_eval_dir(eval_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """Scan eval_offline_epoch_*.json files and normalize validation metrics."""
    if eval_dir is None or not eval_dir.exists():
        return []

    records: List[Dict[str, Any]] = []
    for path in sorted(eval_dir.glob("eval_offline_epoch_*.json")):
        m = EVAL_FILENAME_EPOCH_RE.search(path.name)
        file_epoch = int(m.group(1)) if m else None
        try:
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue

        if not isinstance(payload, dict):
            continue

        epoch = payload.get("epoch", file_epoch)
        try:
            epoch = int(epoch)
        except (TypeError, ValueError):
            continue

        per_joint_mae = _extract_per_joint_mae(payload)
        per_joint_step0 = payload.get("per_joint_step0_mae_deg")
        if not isinstance(per_joint_step0, dict):
            per_joint_step0 = {}
        per_joint_full16 = payload.get("per_joint_full16_mae_deg")
        if not isinstance(per_joint_full16, dict):
            per_joint_full16 = {}

        arm_joints = [j for j in DEFAULT_JOINT_NAMES[:6] if j in per_joint_mae]
        if not arm_joints and len(per_joint_mae) >= 6:
            arm_joints = list(per_joint_mae.keys())[:6]

        arm_mae = _extract_scalar(
            payload,
            (
                "chunk_arm_mae_deg",
                "arm_mae",
                "arm_mae_deg",
                "arm_joint_mae",
                "arm_joint_mae_deg",
                "mean_arm_mae",
                "mean_arm_mae_deg",
                "arm_6dof_mae",
                "step0_arm_mae_deg",
            ),
        )
        if arm_mae is None and arm_joints:
            arm_mae = sum(per_joint_mae[j] for j in arm_joints) / len(arm_joints)

        step0_arm_mae = _extract_scalar(payload, ("step0_arm_mae_deg",))
        full16_arm_mae = _extract_scalar(payload, ("full16_arm_mae_deg",))

        gripper_mae = _extract_scalar(
            payload,
            (
                "chunk_gripper_mae_deg",
                "gripper_mae",
                "gripper_mae_deg",
                "mean_gripper_mae",
                "step0_gripper_mae_deg",
            ),
        )
        if gripper_mae is None and "gripper" in per_joint_mae:
            gripper_mae = per_joint_mae["gripper"]
        elif gripper_mae is None and len(per_joint_mae) >= 7:
            gripper_mae = list(per_joint_mae.values())[6]

        step0_gripper_mae = _extract_scalar(payload, ("step0_gripper_mae_deg",))
        full16_gripper_mae = _extract_scalar(payload, ("full16_gripper_mae_deg",))

        overall_mae = _extract_scalar(
            payload,
            ("overall_mae", "overall_mae_deg", "mean_mae", "mae", "all_joints_mae"),
        )
        if overall_mae is None and per_joint_mae:
            overall_mae = sum(per_joint_mae.values()) / len(per_joint_mae)

        records.append(
            {
                "epoch": epoch,
                "file": str(path),
                "arm_mae": arm_mae,
                "step0_arm_mae": step0_arm_mae,
                "full16_arm_mae": full16_arm_mae,
                "gripper_mae": gripper_mae,
                "step0_gripper_mae": step0_gripper_mae,
                "full16_gripper_mae": full16_gripper_mae,
                "overall_mae": overall_mae,
                "val_total_loss": _extract_scalar(payload, ("val_total_loss",)),
                "val_current_action_loss": _extract_scalar(payload, ("val_current_action_loss",)),
                "val_next_action_loss": _extract_scalar(payload, ("val_next_action_loss",)),
                "val_future_feature_loss": _extract_scalar(payload, ("val_future_feature_loss",)),
                "per_joint_mae": per_joint_mae,
                "per_joint_step0_mae": per_joint_step0,
                "per_joint_full16_mae": per_joint_full16,
                "unit": payload.get("unit", "deg"),
                "num_samples": payload.get("val_frames")
                or payload.get("num_samples")
                or payload.get("num_val_samples")
                or payload.get("val_samples"),
            }
        )

    records.sort(key=lambda r: r["epoch"])
    return records


def plot_training_curves(log_data: Dict[str, Any], output_path: Path) -> None:
    """Generate training_curves.png with total loss, 3 loss terms, epoch mean loss, and LR."""
    steps_data = log_data["steps"]
    epoch_means = log_data["epoch_means"]
    unfreeze_epoch = log_data.get("unfreeze_epoch")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    fig.suptitle("Roll-JEPA Training Progress", fontsize=15, fontweight="bold", y=0.98)

    # Find approximate step of unfreeze_epoch for vertical marker
    unfreeze_step = None
    if unfreeze_epoch is not None and steps_data:
        for rec in steps_data:
            if rec["epoch"] >= unfreeze_epoch:
                unfreeze_step = rec["step"]
                break

    # 1. Total Loss vs Step
    ax = axes[0, 0]
    valid_total = [(r["step"], r["loss"]) for r in steps_data if _is_finite(r["loss"])]
    if valid_total:
        xs, ys = zip(*valid_total)
        xs_list, ys_list = list(xs), list(ys)
        ax.plot(xs_list, ys_list, color="#9ecae1", alpha=0.65, linewidth=1.2, label="Total Loss (raw)")
        smooth = _moving_average(ys_list, window=min(15, max(3, len(ys_list) // 10)))
        ax.plot(xs_list, smooth, color="#08519c", linewidth=2.0, label="Total Loss (smoothed)")
        if unfreeze_step is not None:
            ax.axvline(unfreeze_step, color="#d95f02", linestyle="--", linewidth=1.3, label=f"Unfreeze (ep {unfreeze_epoch})")
        ax.annotate(
            f"Final: {ys_list[-1]:.4f}",
            xy=(xs_list[-1], ys_list[-1]),
            xytext=(-75, 14),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#08519c", alpha=0.85),
            arrowprops=dict(arrowstyle="->", color="#08519c", lw=0.9),
        )
        ax.legend(loc="upper right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No step loss records found", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Total Training Loss vs. Step", fontsize=11, fontweight="bold")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.35)

    # 2. Loss Components vs Step
    ax = axes[0, 1]
    comp_specs = [
        ("action", "Action L1", "#1b9e77"),
        ("next_action", "Next Action L1", "#7570b3"),
        ("future_feature", "JEPA Future Feature MSE", "#e7298a"),
    ]
    plotted_any = False
    for key, label, color in comp_specs:
        pts = [(r["step"], r[key]) for r in steps_data if _is_finite(r[key])]
        if pts:
            xs, ys = zip(*pts)
            xs_list, ys_list = list(xs), list(ys)
            smooth = _moving_average(ys_list, window=min(15, max(3, len(ys_list) // 10)))
            ax.plot(xs_list, ys_list, color=color, alpha=0.25, linewidth=1.0)
            ax.plot(xs_list, smooth, color=color, linewidth=2.0, label=f"{label} (end={ys_list[-1]:.4f})")
            plotted_any = True
    if plotted_any:
        if unfreeze_step is not None:
            ax.axvline(unfreeze_step, color="#d95f02", linestyle="--", linewidth=1.3, label=f"Unfreeze (ep {unfreeze_epoch})")
        ax.legend(loc="upper right", fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "No component loss records found", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Loss Components vs. Step", fontsize=11, fontweight="bold")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Component Loss")
    ax.grid(True, linestyle="--", alpha=0.35)

    # 3. Epoch Mean Loss
    ax = axes[1, 0]
    if epoch_means:
        eps = [r["epoch"] for r in epoch_means]
        mloss = [r["mean_loss"] for r in epoch_means]
        ax.plot(eps, mloss, color="#2b8cbe", marker="o", markersize=4, linewidth=2.0, label="Epoch Mean Loss")
        best_idx = min(range(len(mloss)), key=lambda i: mloss[i])
        ax.scatter([eps[best_idx]], [mloss[best_idx]], color="#e31a1c", s=55, zorder=5, label=f"Min: {mloss[best_idx]:.4f} (ep {eps[best_idx]})")
        if unfreeze_epoch is not None and min(eps) <= unfreeze_epoch <= max(eps):
            ax.axvline(unfreeze_epoch, color="#d95f02", linestyle="--", linewidth=1.3, label=f"Unfreeze (ep {unfreeze_epoch})")
        ax.legend(loc="upper right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No epoch mean_loss records found", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Epoch Mean Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Loss")
    ax.grid(True, linestyle="--", alpha=0.35)

    # 4. Learning Rate Schedule
    ax = axes[1, 1]
    lr_specs = [
        ("lr_vision", "LR Vision", "#d95f02"),
        ("lr_action", "LR Action", "#1b9e77"),
        ("lr_future", "LR Future", "#7570b3"),
    ]
    plotted_lr = False
    for key, label, color in lr_specs:
        pts = [(r["step"], r[key]) for r in steps_data if _is_finite(r[key])]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(list(xs), list(ys), color=color, linewidth=1.8, label=label)
            plotted_lr = True
    if plotted_lr:
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-2, 2))
        ax.yaxis.set_major_formatter(formatter)
        ax.legend(loc="upper right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "No learning rate records found", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Learning Rate Schedule", fontsize=11, fontweight="bold")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Learning Rate")
    ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_validation_assessment(
    eval_records: List[Dict[str, Any]],
    output_path: Path,
    arm_threshold: float,
    gripper_threshold: float,
) -> None:
    """Generate validation_assessment.png with MAE trend and best-epoch per-joint bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150)
    fig.suptitle(
        "Roll-JEPA Offline Validation Assessment (ReBot B601 RS)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    if not eval_records:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No eval_offline_epoch_*.json found yet",
                ha="center",
                va="center",
                fontsize=11,
                color="#555555",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return

    # Select best epoch by arm_mae (fallback to overall_mae)
    def _rank_key(rec: Dict[str, Any]) -> float:
        if _is_finite(rec.get("arm_mae")):
            return float(rec["arm_mae"])
        if _is_finite(rec.get("overall_mae")):
            return float(rec["overall_mae"])
        return float("inf")

    best_rec = min(eval_records, key=_rank_key)

    # Left subplot: MAE trend across epochs
    ax = axes[0]
    epochs = [r["epoch"] for r in eval_records]
    arm_vals = [r["arm_mae"] for r in eval_records]
    step0_arm_vals = [r.get("step0_arm_mae") for r in eval_records]
    grip_vals = [r["gripper_mae"] for r in eval_records]
    val_loss_vals = [r.get("val_total_loss") for r in eval_records]

    if any(_is_finite(v) for v in arm_vals):
        pts = [(e, v) for e, v in zip(epochs, arm_vals) if _is_finite(v)]
        ex, ey = zip(*pts)
        ax.plot(list(ex), list(ey), marker="o", linewidth=2.3, color="#1f78b4", label="Arm 6-Joint MAE (Exec-8 Chunk)")
        for x_pt, y_pt in pts:
            ax.annotate(f"{y_pt:.2f}°", (x_pt, y_pt), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1f78b4")

    if any(_is_finite(v) for v in step0_arm_vals):
        pts = [(e, v) for e, v in zip(epochs, step0_arm_vals) if _is_finite(v)]
        ex, ey = zip(*pts)
        ax.plot(list(ex), list(ey), marker="d", linewidth=1.9, linestyle="--", color="#33a02c", label="Arm 6-Joint MAE (Step-0)")

    if any(_is_finite(v) for v in grip_vals):
        pts = [(e, v) for e, v in zip(epochs, grip_vals) if _is_finite(v)]
        ex, ey = zip(*pts)
        ax.plot(list(ex), list(ey), marker="s", linewidth=2.0, linestyle="-.", color="#ff7f00", label="Gripper MAE (Exec-8 Chunk)")

    ax.axhline(arm_threshold, color="#e31a1c", linestyle="--", linewidth=1.4, label=f"Arm Ref ({arm_threshold:.1f}°)")
    ax.axhline(2.5, color="#33a02c", linestyle=":", linewidth=1.2, label="Strong Target (2.5°)")

    if _is_finite(best_rec.get("arm_mae")):
        ax.scatter(
            [best_rec["epoch"]],
            [best_rec["arm_mae"]],
            s=105,
            facecolors="none",
            edgecolors="#e31a1c",
            linewidths=2.1,
            zorder=6,
            label=f"Best Ep {best_rec['epoch']} ({best_rec['arm_mae']:.2f}°)",
        )

    ax.set_title("Validation MAE Trend Across Checkpoints", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (deg)")
    ax.set_xticks(epochs)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Optional secondary axis for val_total_loss
    if any(_is_finite(v) for v in val_loss_vals):
        pts = [(e, v) for e, v in zip(epochs, val_loss_vals) if _is_finite(v)]
        ex, ey = zip(*pts)
        ax2 = ax.twinx()
        ax2.plot(list(ex), list(ey), marker="^", linewidth=1.4, linestyle=":", color="#6a3d9a", alpha=0.75, label="Val Total Loss")
        ax2.set_ylabel("Val Total Loss", color="#6a3d9a", fontsize=9.5)
        ax2.tick_params(axis="y", labelcolor="#6a3d9a")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8)
    else:
        ax.legend(loc="best", fontsize=8.2)

    # Right subplot: Best epoch per-joint MAE bar chart (Exec-8 Chunk vs Step-0)
    ax = axes[1]
    per_joint = best_rec.get("per_joint_mae", {})
    per_joint_step0 = best_rec.get("per_joint_step0_mae", {})
    if per_joint:
        ordered_names = [j for j in DEFAULT_JOINT_NAMES if j in per_joint]
        for j in per_joint:
            if j not in ordered_names:
                ordered_names.append(j)
        values = [per_joint[j] for j in ordered_names]
        has_step0 = all(j in per_joint_step0 for j in ordered_names)

        x_pos = list(range(len(ordered_names)))
        if has_step0:
            step0_vals = [per_joint_step0[j] for j in ordered_names]
            w = 0.36
            bars_s0 = ax.bar(
                [x - w / 2 for x in x_pos],
                step0_vals,
                width=w,
                color=["#74c476" if j != "gripper" else "#fdae6b" for j in ordered_names],
                edgecolor="#333333",
                linewidth=0.6,
                label="Step-0 MAE",
            )
            bars_ch = ax.bar(
                [x + w / 2 for x in x_pos],
                values,
                width=w,
                color=[
                    ("#ff7f00" if v <= gripper_threshold else "#d95f02")
                    if j == "gripper"
                    else ("#2b8cbe" if v <= arm_threshold else "#e31a1c")
                    for j, v in zip(ordered_names, values)
                ],
                edgecolor="#333333",
                linewidth=0.6,
                label="Exec-8 Chunk MAE",
            )
            max_val = max(max(values), max(step0_vals))
            for bar, val in zip(bars_s0, step0_vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, val + max_val * 0.015 + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color="#238b45")
            for bar, val in zip(bars_ch, values):
                ax.text(bar.get_x() + bar.get_width() / 2.0, val + max_val * 0.015 + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111")
        else:
            colors = []
            for j, v in zip(ordered_names, values):
                if j == "gripper":
                    colors.append("#ff7f00" if v <= gripper_threshold else "#d95f02")
                else:
                    colors.append("#2b8cbe" if v <= arm_threshold else "#e31a1c")
            max_val = max(values)
            bars = ax.bar(x_pos, values, color=colors, edgecolor="#333333", linewidth=0.7, width=0.62)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2.0, val + max_val * 0.02 + 0.05, f"{val:.2f}°", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.axhline(arm_threshold, color="#e31a1c", linestyle="--", linewidth=1.4, label=f"Arm Ref ({arm_threshold:.1f}°)")
        ax.axhline(2.5, color="#33a02c", linestyle=":", linewidth=1.2, label="Strong Target (2.5°)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(ordered_names, rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0.0, max(max_val * 1.22, arm_threshold * 1.25))
        ax.legend(loc="upper left", fontsize=8.0)
    else:
        ax.text(0.5, 0.5, "Per-joint MAE not present in eval JSON", ha="center", va="center", transform=ax.transAxes)

    best_arm_str = f"{best_rec['arm_mae']:.2f}°" if _is_finite(best_rec.get("arm_mae")) else "N/A"
    best_s0_str = f", Step-0: {best_rec['step0_arm_mae']:.2f}°" if _is_finite(best_rec.get("step0_arm_mae")) else ""
    ax.set_title(
        f"Best Ep {best_rec['epoch']} Per-Joint MAE (Chunk Arm: {best_arm_str}{best_s0_str})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_ylabel("MAE (deg)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def assess_training(
    log_data: Dict[str, Any],
    eval_records: List[Dict[str, Any]],
    arm_threshold: float,
    gripper_threshold: float,
) -> Dict[str, Any]:
    """Perform engineering feasibility assessment and produce actionable diagnostics."""
    steps = log_data["steps"]
    epoch_means = log_data["epoch_means"]
    has_nan_or_inf = log_data["has_nan_or_inf"]

    # Training summary
    valid_losses = [r["loss"] for r in steps if _is_finite(r["loss"])]
    valid_action = [r["action"] for r in steps if _is_finite(r["action"])]
    valid_next_action = [r["next_action"] for r in steps if _is_finite(r["next_action"])]
    valid_future = [r["future_feature"] for r in steps if _is_finite(r["future_feature"])]

    initial_loss = valid_losses[0] if valid_losses else None
    final_loss = valid_losses[-1] if valid_losses else None
    convergence_ratio = (
        (initial_loss - final_loss) / initial_loss
        if (initial_loss is not None and final_loss is not None and initial_loss > 1e-12)
        else None
    )

    best_loss_epoch = None
    min_epoch_mean_loss = None
    loss_still_decreasing = False
    if epoch_means:
        best_ep_rec = min(epoch_means, key=lambda x: x["mean_loss"])
        best_loss_epoch = best_ep_rec["epoch"]
        min_epoch_mean_loss = best_ep_rec["mean_loss"]
        if len(epoch_means) >= 4:
            early_tail = sum(r["mean_loss"] for r in epoch_means[-4:-2]) / 2.0
            late_tail = sum(r["mean_loss"] for r in epoch_means[-2:]) / 2.0
            if early_tail > 1e-12 and (early_tail - late_tail) / early_tail > 0.05:
                loss_still_decreasing = True

    training_summary = {
        "log_exists": log_data["exists"],
        "total_logged_points": len(steps),
        "last_step": steps[-1]["step"] if steps else 0,
        "last_epoch": (
            epoch_means[-1]["epoch"]
            if epoch_means
            else (steps[-1]["epoch"] if steps else 0)
        ),
        "unfreeze_epoch": log_data.get("unfreeze_epoch"),
        "has_nan_or_inf": has_nan_or_inf,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "convergence_drop_ratio": convergence_ratio,
        "min_epoch_mean_loss": min_epoch_mean_loss,
        "best_loss_epoch": best_loss_epoch,
        "final_action_loss": valid_action[-1] if valid_action else None,
        "final_next_action_loss": valid_next_action[-1] if valid_next_action else None,
        "final_future_feature_loss": valid_future[-1] if valid_future else None,
        "loss_still_decreasing": loss_still_decreasing,
    }

    # Validation summary
    best_eval = None
    overfitting_detected = False
    if eval_records:
        valid_evals = [r for r in eval_records if _is_finite(r.get("arm_mae"))]
        if valid_evals:
            best_eval = min(valid_evals, key=lambda r: float(r["arm_mae"]))
            if len(valid_evals) >= 3:
                latest = valid_evals[-1]
                if (
                    latest["epoch"] > best_eval["epoch"]
                    and latest["arm_mae"] > best_eval["arm_mae"] * 1.15
                    and (latest["arm_mae"] - best_eval["arm_mae"]) > 0.3
                ):
                    overfitting_detected = True
        else:
            best_eval = eval_records[-1]

    best_grip_pct = (
        round(float(best_eval["gripper_mae"]) / DEFAULT_GRIPPER_RANGE_DEG * 100.0, 2)
        if (best_eval and _is_finite(best_eval.get("gripper_mae")))
        else None
    )
    best_step0_grip_pct = (
        round(float(best_eval["step0_gripper_mae"]) / DEFAULT_GRIPPER_RANGE_DEG * 100.0, 2)
        if (best_eval and _is_finite(best_eval.get("step0_gripper_mae")))
        else None
    )

    validation_summary = {
        "num_eval_checkpoints": len(eval_records),
        "evaluated_epochs": [r["epoch"] for r in eval_records],
        "best_epoch": best_eval["epoch"] if best_eval else None,
        "best_arm_mae_deg": best_eval["arm_mae"] if best_eval else None,
        "best_step0_arm_mae_deg": best_eval.get("step0_arm_mae") if best_eval else None,
        "best_full16_arm_mae_deg": best_eval.get("full16_arm_mae") if best_eval else None,
        "best_gripper_mae_deg": best_eval["gripper_mae"] if best_eval else None,
        "best_gripper_mae_pct_of_310_12deg": best_grip_pct,
        "best_step0_gripper_mae_deg": best_eval.get("step0_gripper_mae") if best_eval else None,
        "best_step0_gripper_mae_pct_of_310_12deg": best_step0_grip_pct,
        "best_val_total_loss": best_eval.get("val_total_loss") if best_eval else None,
        "best_overall_mae_deg": best_eval["overall_mae"] if best_eval else None,
        "best_per_joint_mae_deg": best_eval["per_joint_mae"] if best_eval else {},
        "best_per_joint_step0_mae_deg": best_eval.get("per_joint_step0_mae", {}) if best_eval else {},
        "overfitting_detected": overfitting_detected,
    }

    # JEPA representation collapse check
    collapse_suspected = False
    collapse_reason = None
    if valid_future and valid_action:
        peak_future = max(valid_future)
        tail_future = sum(valid_future[-min(5, len(valid_future)):]) / min(5, len(valid_future))
        tail_action = sum(valid_action[-min(5, len(valid_action)):]) / min(5, len(valid_action))
        arm_mae_bad = (
            best_eval is not None
            and _is_finite(best_eval.get("arm_mae"))
            and best_eval["arm_mae"] > arm_threshold
        )
        future_collapsed = (tail_future < 1e-4) or (
            peak_future > 1e-3 and tail_future / peak_future < 0.01 and tail_future < 5e-4
        )
        if future_collapsed and (tail_action > 0.15 or arm_mae_bad):
            collapse_suspected = True
            collapse_reason = (
                f"future_feature_loss dropped to {tail_future:.2e} (peak {peak_future:.4f}) "
                f"while action_loss={tail_action:.4f}"
                + (
                    f" and best_arm_mae={best_eval['arm_mae']:.2f}°"
                    if arm_mae_bad
                    else ""
                )
            )

    # Diagnostics & feasibility decision
    diagnostics: List[str] = []
    recommendations: List[str] = []
    feasible = False
    status = "PENDING_EVAL"

    if has_nan_or_inf:
        status = "UNSTABLE"
        diagnostics.append("训练日志中检测到 NaN 或 Inf，优化过程存在数值不稳定。")
        recommendations.append("降低学习率（如减半）、检查梯度裁剪 grad_clip_norm 以及输入数据归一化统计量。")
    elif collapse_suspected:
        status = "REPRESENTATION_COLLAPSE"
        diagnostics.append(f"疑似 JEPA 表示坍塌：{collapse_reason}。")
        recommendations.append("检查目标编码器 EMA 动量（建议 0.996~0.999）与 future_feature_loss 权重，必要时增大 vision_dropout 或延后 backbone 解冻。")
    elif best_eval is None or not _is_finite(best_eval.get("arm_mae")):
        status = "PENDING_EVAL"
        diagnostics.append("尚未发现包含有效臂关节 MAE 的离线验证结果（eval_offline_epoch_*.json），暂无法确认工程可行性。")
        recommendations.append("请先对已保存的 checkpoint 运行离线验证脚本，再重新执行本汇报脚本。")
    else:
        best_arm = float(best_eval["arm_mae"])
        best_grip = best_eval.get("gripper_mae")
        arm_ok = best_arm <= arm_threshold
        grip_ok = (best_grip is None) or (float(best_grip) <= gripper_threshold)

        # Identify worst joints
        per_joint = best_eval.get("per_joint_mae", {})
        bad_arm_joints = [
            f"{j}={v:.2f}°"
            for j, v in per_joint.items()
            if j != "gripper" and v > arm_threshold
        ]

        if arm_ok and grip_ok:
            feasible = True
            status = "FEASIBLE"
            quality_tag = "优秀 (<2.5°)" if best_arm <= 2.5 else "工程可用 (<=3.0°)"
            diagnostics.append(
                f"最佳 checkpoint 为 epoch {best_eval['epoch']}，6 臂关节平均 MAE = {best_arm:.2f}°（{quality_tag}），达到预设阈值 <= {arm_threshold:.1f}°。"
            )
            if best_grip is not None:
                grip_pct_str = f"（占 {DEFAULT_GRIPPER_RANGE_DEG:.2f}° 全行程的 {best_grip_pct:.2f}%）" if best_grip_pct is not None else ""
                diagnostics.append(
                    f"夹爪 Exec-8 MAE = {best_grip:.2f}°{grip_pct_str}（阈值 <= {gripper_threshold:.1f}°），处于合理范围。"
                )
            if overfitting_detected:
                diagnostics.append(
                    f"注意：后续 epoch 验证误差较 epoch {best_eval['epoch']} 出现回升，存在轻度过拟合趋势。"
                )
                recommendations.append(
                    f"建议直接选用 epoch {best_eval['epoch']} 权重部署/推理，或后续微调时启用早停并略微调大 dropout。"
                )
            else:
                recommendations.append(
                    f"模型已满足工程可用标准，可使用 epoch {best_eval['epoch']} 的 checkpoint 进行真机/仿真闭环测试。"
                )
        else:
            feasible = False
            if overfitting_detected:
                status = "OVERFITTING"
                diagnostics.append(
                    f"验证集误差未达标（最佳臂关节 MAE = {best_arm:.2f}° > {arm_threshold:.1f}°），且后续 epoch 误差回升，判定为过拟合。"
                )
                recommendations.append(
                    "建议增大 action_dropout / vision_dropout、增加数据增强或 weight_decay，并基于验证集执行早停。"
                )
            else:
                status = "NEEDS_MORE_TRAINING"
                diagnostics.append(
                    f"验证集误差尚未达标：最佳臂关节 MAE = {best_arm:.2f}°（目标 <= {arm_threshold:.1f}°）"
                    + (
                        f"，夹爪 MAE = {best_grip:.2f}°（目标 <= {gripper_threshold:.1f}°）"
                        if best_grip is not None
                        else ""
                    )
                    + "。"
                )
                if bad_arm_joints:
                    diagnostics.append(f"超标臂关节：{', '.join(bad_arm_joints)}。")
                if loss_still_decreasing or (
                    convergence_ratio is not None and convergence_ratio > 0.2
                ):
                    diagnostics.append("训练 Loss 仍呈下降趋势，当前主要表现为欠拟合。")
                    recommendations.append(
                        "建议从最新 checkpoint 继续训练（--resume），增加训练 epoch 并关注解冻视觉骨干后的收敛曲线。"
                    )
                else:
                    diagnostics.append("训练 Loss 下降趋缓但验证误差仍偏高，可能存在学习率调度过早衰减或容量/特征瓶颈。")
                    recommendations.append(
                        "建议检查学习率调度（lr_min / warmup）、确认视觉骨干是否已解冻微调，或调整 action_loss 与 future_feature_loss 权重比例后继续训练。"
                    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feasible": feasible,
        "status": status,
        "thresholds": {
            "arm_mae_deg": arm_threshold,
            "gripper_mae_deg": gripper_threshold,
        },
        "training_summary": training_summary,
        "jepa_collapse_check": {
            "suspected": collapse_suspected,
            "reason": collapse_reason,
        },
        "validation_summary": validation_summary,
        "diagnostics": diagnostics,
        "recommendations": recommendations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Roll-JEPA training curves & offline validation assessment."
    )
    parser.add_argument(
        "--train_log",
        type=str,
        required=True,
        help="Path to train.log produced by train_roll_jepa.py",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        required=True,
        help="Directory containing eval_offline_epoch_*.json files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for PNG charts and assessment.json",
    )
    parser.add_argument(
        "--arm_mae_threshold",
        type=float,
        default=3.0,
        help="Engineering feasibility threshold for 6-joint arm mean MAE in degrees (default: 3.0)",
    )
    parser.add_argument(
        "--gripper_mae_threshold",
        type=float,
        default=5.0,
        help="Engineering feasibility threshold for gripper MAE (default: 5.0)",
    )
    args = parser.parse_args()

    train_log_path = Path(args.train_log)
    eval_dir_path = Path(args.eval_dir)
    output_dir_path = Path(args.output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    log_data = parse_train_log(train_log_path)
    eval_records = parse_eval_dir(eval_dir_path)

    training_curve_png = output_dir_path / "training_curves.png"
    validation_png = output_dir_path / "validation_assessment.png"
    assessment_json_path = output_dir_path / "assessment.json"

    plot_training_curves(log_data, training_curve_png)
    plot_validation_assessment(
        eval_records,
        validation_png,
        arm_threshold=args.arm_mae_threshold,
        gripper_threshold=args.gripper_mae_threshold,
    )

    assessment = assess_training(
        log_data,
        eval_records,
        arm_threshold=args.arm_mae_threshold,
        gripper_threshold=args.gripper_mae_threshold,
    )
    assessment["inputs"] = {
        "train_log": str(train_log_path),
        "eval_dir": str(eval_dir_path),
    }
    assessment["outputs"] = {
        "training_curves_png": str(training_curve_png),
        "validation_assessment_png": str(validation_png),
        "assessment_json": str(assessment_json_path),
    }

    with assessment_json_path.open("w", encoding="utf-8") as f:
        json.dump(assessment, f, indent=2, ensure_ascii=False)

    print(f"[Report] Saved training curves: {training_curve_png}")
    print(f"[Report] Saved validation assessment: {validation_png}")
    print(f"[Report] Saved feasibility report: {assessment_json_path}")
    print(
        f"[Assessment] feasible={assessment['feasible']} status={assessment['status']} "
        f"best_epoch={assessment['validation_summary']['best_epoch']} "
        f"best_arm_mae={assessment['validation_summary']['best_arm_mae_deg']}"
    )


if __name__ == "__main__":
    main()
