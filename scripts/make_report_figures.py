"""Generate publication-quality figures and visual storyboards from experiment JSON logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tyro


def _load_json(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def make_training_and_benchmark_fig(eval_dir: Path, runs_dir: Path, out_files: list[Path]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), dpi=220)

    # Left panel: Training L1 curves
    ax = axes[0]
    curves = [
        ("ACT Lift (6-DoF)", runs_dir / "act_lift" / "history.json", "#d62728", "-"),
        ("ACT Stack (6-DoF)", runs_dir / "act_stack" / "history.json", "#2ca02c", "-"),
        ("ACT Sort (12-DoF)", runs_dir / "act_sort" / "history.json", "#1f77b4", "-"),
        ("LangACT-Atomic (12-DoF)", runs_dir / "lang_act_atomic" / "history.json", "#9467bd", "--"),
        ("LangACT-Flat B1 (12-DoF)", runs_dir / "lang_act_flat" / "history.json", "#8c564b", ":"),
    ]
    plotted = 0
    for label, p, col, ls in curves:
        data = _load_json(p)
        if data and data.get("history"):
            xs = [h["step"] / 1000.0 for h in data["history"]]
            ys = [h["l1"] for h in data["history"]]
            ax.plot(xs, ys, label=label, color=col, linestyle=ls, linewidth=1.8)
            plotted += 1
    ax.set_xlabel("Training Steps (k)", fontsize=10)
    ax.set_ylabel("Action Chunk L1 Loss (EMA)", fontsize=10)
    ax.set_title("(a) Visuomotor Policy Training Curves", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    if plotted:
        ax.legend(fontsize=8, frameon=True, loc="upper right")

    # Right panel: Track 1 closed-loop 50-seed success rates
    ax2 = axes[1]
    tasks = ["lift", "stack", "sort"]
    task_labels = ["Lift\n(Single-Arm)", "Stack\n(Single-Arm)", "Sort\n(Dual-Arm)"]

    def _get_rate(fname: str) -> float | None:
        d = _load_json(eval_dir / fname)
        return float(d["success_rate"]) * 100.0 if d else None

    act_rates = [_get_rate(f"act_{t}_eval.json") or 0.0 for t in tasks]
    smol_rates = [_get_rate(f"smolvla_{t}_eval.json") for t in tasks]
    has_smol = any(r is not None for r in smol_rates)

    x = np.arange(len(tasks))
    width = 0.28 if has_smol else 0.40

    if has_smol:
        b1 = ax2.bar(x - width / 2, act_rates, width, label="ACT (Ours, RGB+Proprio)", color="#1f77b4")
        s_vals = [r if r is not None else 0.0 for r in smol_rates]
        b2 = ax2.bar(x + width / 2, s_vals, width, label="SmolVLA Fine-Tuned", color="#ff7f0e")
        bars_groups = [b1, b2]
    else:
        b1 = ax2.bar(x, act_rates, width, label="ACT (RGB+Proprio)", color="#1f77b4")
        bars_groups = [b1]

    for grp in bars_groups:
        for rect in grp:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    act_meta = _load_json(eval_dir / "act_lift_eval.json")
    smol_meta = _load_json(eval_dir / "smolvla_lift_eval.json")
    act_n = int(act_meta.get("num_episodes", 50)) if act_meta else 50
    if has_smol and smol_meta:
        smol_n = int(smol_meta.get("num_episodes", 30))
        eval_title = (
            f"(b) Track 1 Simulation Evaluation ({act_n} Held-Out Seeds)"
            if act_n == smol_n
            else f"(b) Track 1 Sim Eval (ACT: {act_n} Seeds, SmolVLA: {smol_n} Seeds)"
        )
    else:
        eval_title = f"(b) Track 1 Simulation Evaluation ({act_n} Held-Out Seeds)"

    ax2.axhline(50.0, color="#d62728", linestyle="--", linewidth=1.2, label="Course Full-Credit Bar (50%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(task_labels, fontsize=9.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)
    ax2.set_title(eval_title, fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, frameon=True, loc="upper right")

    plt.tight_layout(pad=0.8)
    for out_f in out_files:
        out_f.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_f, bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_vlm_and_longsort_fig(eval_dir: Path, out_files: list[Path]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8), dpi=220)

    # Left: Offline VLM Prototype Comparison & Ablations
    ax = axes[0]
    vlm_data = _load_json(eval_dir / "vlm_prototype_results.json")
    if vlm_data and vlm_data.get("models"):
        labels = []
        plan_accs = []
        ver_f1s = []
        lats = []
        for mname, mvals in vlm_data["models"].items():
            labels.append(mname)
            plan_accs.append(mvals["plan_accuracy"] * 100.0)
            ver_f1s.append(mvals["verifier"]["f1"] * 100.0)
            lats.append(mvals["telemetry"]["mean_latency_s"])
        for ab_k, ab_lbl in [("no_zone_ann", "No Zone Overlay"), ("front_only_no_wrist", "Front Only")]:
            if ab_k in vlm_data.get("ablations", {}):
                abv = vlm_data["ablations"][ab_k]
                labels.append(ab_lbl)
                plan_accs.append(abv["plan_accuracy"] * 100.0)
                ver_f1s.append(abv["verifier"]["f1"] * 100.0)
                lats.append(abv["mean_latency_s"])

        x = np.arange(len(labels))
        w = 0.36
        r1 = ax.bar(x - w / 2, plan_accs, w, label="Plan Exact Match (%)", color="#2b5c8f")
        r2 = ax.bar(x + w / 2, ver_f1s, w, label="Verifier F1 (%)", color="#2ca02c")
        for idx, (a, b) in enumerate(zip(r1, r2)):
            ax.text(a.get_x() + a.get_width() / 2, a.get_height() + 1.5, f"{a.get_height():.0f}%", ha="center", fontsize=7.5)
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl}\n({lat:.1f}s)" for lbl, lat in zip(labels, lats)], fontsize=8, rotation=12)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Score (%)", fontsize=10)
        ax.set_title("(a) VLM Planner & Verifier Benchmark (Paratera API)", fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="lower right")

    # Right: LongSort B1-B3 vs Ours
    ax2 = axes[1]
    bench = _load_json(eval_dir / "longsort_benchmark_results.json")
    if bench and bench.get("suites"):
        suite_keys = [
            ("longsort_l1", "L1\n(4-step)"),
            ("longsort_l2_seen", "L2 Seen\n(8-step)"),
            ("longsort_l2_ood", "L2 OOD\n(8-step)"),
            ("longsort_l3_seen", "L3 Seen\n(Stack)"),
            ("longsort_l3_ood", "L3 OOD\n(Stack)"),
            ("drop_recovery_l1", "Drop\nRecovery"),
        ]
        present = [(k, lbl) for k, lbl in suite_keys if k in bench["suites"]]
        methods = [
            ("B1_flat", "B1: Flat VLA", "#7f7f7f"),
            ("B3_open_loop", "B3: Open-Loop VLM", "#ff7f0e"),
            ("Ours_closed_loop", "Ours: Closed-Loop VLM", "#1f77b4"),
            ("B2_oracle", "B2: Oracle Switch (UB)", "#2ca02c"),
        ]
        x = np.arange(len(present))
        w = 0.19
        for m_idx, (mk, mlbl, mcol) in enumerate(methods):
            vals = [
                bench["suites"][sk].get(mk, {}).get("success_rate", 0.0) * 100.0
                for sk, _ in present
            ]
            offset = (m_idx - 1.5) * w
            bars = ax2.bar(x + offset, vals, w, label=mlbl, color=mcol)
            for b in bars:
                h = b.get_height()
                if h >= 5:
                    ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", fontsize=6.2)

        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for _, lbl in present], fontsize=8.5)
        ax2.set_ylim(0, 130)
        ax2.set_ylabel("Task Success Rate (%)", fontsize=10)
        mode_tag = "VLM Closed-Loop w/ Primitives" if bench.get("executor_mode") == "primitive" else "Closed-Loop VLM + VLA"
        ax2.set_title(f"(b) LongSort & Drop-Recovery: B1–B3 vs. Ours ({mode_tag})", fontsize=10.0, fontweight="bold")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=7.5, ncol=2, loc="upper right", frameon=True)

    plt.tight_layout(pad=0.8)
    for out_f in out_files:
        out_f.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_f, bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_drop_storyboard(eval_dir: Path, out_files: list[Path]) -> None:
    sb_dir = eval_dir / "drop_storyboard"
    meta_path = sb_dir / "storyboard.json"
    if not meta_path.is_file():
        return
    items = json.loads(meta_path.read_text(encoding="utf-8"))
    if not items:
        return
    # Pick up to 5 representative frames (including any failure/replan event!)
    chosen = []
    for it in items:
        if not it["vlm_satisfied"]:
            chosen.append(it)
    for it in items:
        if it not in chosen and len(chosen) < 5:
            chosen.append(it)
    chosen.sort(key=lambda x: x["t"])
    chosen = chosen[:5]

    fig, axes = plt.subplots(1, len(chosen), figsize=(3.1 * len(chosen), 2.7), dpi=200)
    if len(chosen) == 1:
        axes = [axes]
    for ax, it in zip(axes, chosen):
        img = np.asarray(Image.open(sb_dir / it["file"]))
        ax.imshow(img)
        status = "PASS" if it["vlm_satisfied"] else "FAIL->REPLAN"
        col = "#1b7837" if it["vlm_satisfied"] else "#b2182b"
        short_sub = it["subtask"].replace(" arm:", ":")
        ax.set_title(f"t={it['t']} [{status}]\n{short_sub}", fontsize=7.8, color=col, pad=3)
        ax.axis("off")

    plt.tight_layout(pad=0.4)
    for out_f in out_files:
        out_f.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_f, bbox_inches="tight", dpi=200)
    plt.close(fig)


def main(
    eval_dir: str = "outputs/eval",
    runs_dir: str = "outputs/runs",
    fig_dir: str = "outputs/figures",
    report_fig_dir: str = "midterm_report/figures",
) -> None:
    ed = Path(eval_dir)
    rd = Path(runs_dir)
    fd = Path(fig_dir)
    rfd = Path(report_fig_dir)

    make_training_and_benchmark_fig(ed, rd, [fd / "training_and_benchmark.png", rfd / "training_and_benchmark.png"])
    make_vlm_and_longsort_fig(ed, [fd / "vlm_and_longsort.png", rfd / "vlm_and_longsort.png"])
    make_drop_storyboard(ed, [fd / "closed_loop_recovery_storyboard.png", rfd / "closed_loop_recovery_storyboard.png"])
    print(f"Generated report figures in {fd} and {rfd}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
