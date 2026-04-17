import json
from pathlib import Path
import matplotlib.pyplot as plt

CHECKPOINTS_DIR = Path("checkpoints")
EXCLUDE_PREFIXES = ["smoke"]


def get_run_dirs():
    dirs = sorted(CHECKPOINTS_DIR.glob("*"))
    runs = []
    for d in dirs:
        if not d.is_dir():
            continue
        name = d.name
        if any(name.startswith(p) for p in EXCLUDE_PREFIXES):
            continue
        metrics_file = d / "metrics.jsonl"
        summary_file = d / "summary.json"
        if metrics_file.exists() and summary_file.exists():
            runs.append((name, d))
    return runs


def parse_run(name, run_dir):
    metrics_path = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"

    with open(summary_path) as f:
        config = json.load(f)["config"]

    train_steps, train_loss, train_perplexity = [], [], []
    eval_steps, val_loss, val_perplexity = [], [], []

    with open(metrics_path) as f:
        for line in f:
            entry = json.loads(line)
            step = entry["step"]
            if entry["type"] == "train":
                train_steps.append(step)
                train_loss.append(entry["train_loss"])
                train_perplexity.append(entry["train_perplexity"])
            elif entry["type"] == "eval":
                eval_steps.append(step)
                val_loss.append(entry["val_loss"])
                val_perplexity.append(entry["val_perplexity"])

    params = {
        "lr": config.get("learning_rate"),
        "warmup": config.get("warmup_steps"),
        "wd": config.get("weight_decay"),
        "beta1": config.get("beta1"),
        "beta2": config.get("beta2"),
        "epsilon": config.get("epsilon"),
    }

    return {
        "name": name,
        "train_steps": train_steps,
        "train_loss": train_loss,
        "train_perplexity": train_perplexity,
        "eval_steps": eval_steps,
        "val_loss": val_loss,
        "val_perplexity": val_perplexity,
        "params": params,
    }


def group_runs_by_phase(runs):
    phases = {"baseline": [], "phase1": [], "phase2": [], "phase3": []}
    for name, run_dir in runs:
        if name == "hw1_baseline":
            phases["baseline"].append(parse_run(name, run_dir))
        elif name.startswith("phase1_"):
            phases["phase1"].append(parse_run(name, run_dir))
        elif name.startswith("phase2_"):
            phases["phase2"].append(parse_run(name, run_dir))
        elif name.startswith("phase3_"):
            phases["phase3"].append(parse_run(name, run_dir))
    return phases


def format_legend_label(run):
    p = run["params"]
    short_name = run["name"].replace("hw1_baseline", "baseline")
    return (
        f"{short_name}  "
        f"lr={p['lr']}, warmup={p['warmup']}, wd={p['wd']}, "
        f"β1={p['beta1']}, β2={p['beta2']}, ε={p['epsilon']}"
    )


def plot_runs(runs, metric_x, metric_y, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = plt.cm.tab10.colors

    for i, run in enumerate(runs):
        color = colors[i % len(colors)]
        x_data = run[metric_x]
        y_data = run[metric_y]
        label = format_legend_label(run)
        ax.plot(x_data, y_data, label=label, color=color, linewidth=1.5)

    ax.set_xlabel("Steps", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(filename, dpi=150)
    print(f"Saved {filename}")
    plt.close(fig)


def main():
    run_dirs = get_run_dirs()
    phases = group_runs_by_phase(run_dirs)

    for phase_name in ["phase1", "phase2", "phase3"]:
        runs = phases[phase_name]
        if not runs:
            print(f"No runs found for {phase_name}")
            continue

        plot_runs(
            runs,
            "train_steps",
            "train_loss",
            f"{phase_name.capitalize()} - Training Loss",
            "Loss",
            f"plot_{phase_name}_train_loss.png",
        )
        plot_runs(
            runs,
            "eval_steps",
            "val_loss",
            f"{phase_name.capitalize()} - Validation Loss",
            "Loss",
            f"plot_{phase_name}_val_loss.png",
        )
        plot_runs(
            runs,
            "train_steps",
            "train_perplexity",
            f"{phase_name.capitalize()} - Training Perplexity",
            "Perplexity",
            f"plot_{phase_name}_train_perplexity.png",
        )
        plot_runs(
            runs,
            "eval_steps",
            "val_perplexity",
            f"{phase_name.capitalize()} - Validation Perplexity",
            "Perplexity",
            f"plot_{phase_name}_val_perplexity.png",
        )

    print(
        f"Done. Generated {len(runs) * 4} plots for baseline + {' + '.join([str(len(phases[p])) for p in ['phase1', 'phase2', 'phase3']])} runs = 6 plots total."
    )


if __name__ == "__main__":
    main()
