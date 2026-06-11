from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


DEFAULT_FORMATS = ("svg", "pdf", "tiff", "png")


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_output_dir(config_path: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir
    config = load_json(config_path)
    configured_output = config.get("output_dir")
    if not configured_output:
        raise ValueError(f"No output_dir found in {config_path}")
    return Path(configured_output)


def metric_rows(log_history: list[dict]) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for item in log_history:
        step = int(item.get("step", 0))
        epoch = item.get("epoch")
        for metric in ("loss", "eval_loss", "learning_rate"):
            if metric in item:
                rows.append(
                    {
                        "metric": metric,
                        "step": step,
                        "epoch": "" if epoch is None else float(epoch),
                        "value": float(item[metric]),
                    }
                )
    return rows


def final_metrics(output_dir: Path) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name in ("train_results.json", "eval_results.json"):
        path = output_dir / name
        if not path.exists():
            continue
        payload = load_json(path)
        for key, value in payload.items():
            if isinstance(value, int | float):
                metrics[key] = float(value)
    return metrics


def write_source_data(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["metric", "step", "epoch", "value"])
        writer.writeheader()
        writer.writerows(rows)


def setup_matplotlib():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt


def values_for(rows: list[dict[str, float | int | str]], metric: str) -> tuple[list[int], list[float]]:
    selected = [row for row in rows if row["metric"] == metric]
    return [int(row["step"]) for row in selected], [float(row["value"]) for row in selected]


def save_figure(fig, output_base: Path, formats: Iterable[str], dpi: int) -> list[str]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = output_base.with_suffix(f".{fmt}")
        kwargs = {"bbox_inches": "tight"}
        if fmt.lower() in {"png", "tif", "tiff", "jpg", "jpeg"}:
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        written.append(str(path))
    return written


def plot_training_diagnostics(
    output_dir: Path,
    figure_dir: Path | None = None,
    basename: str = "clip_training_diagnostics",
    formats: Iterable[str] = DEFAULT_FORMATS,
    dpi: int = 600,
) -> dict[str, list[str] | str]:
    trainer_state_path = output_dir / "trainer_state.json"
    if not trainer_state_path.exists():
        raise FileNotFoundError(
            f"Training state not found: {trainer_state_path}. "
            "This usually means training failed before Trainer.save_state() ran. "
            "Check the training traceback above this plotting step."
        )
    trainer_state = load_json(trainer_state_path)
    rows = metric_rows(trainer_state.get("log_history", []))
    if not rows:
        raise ValueError(f"No loss, eval_loss, or learning_rate records found in {output_dir / 'trainer_state.json'}")

    figure_dir = figure_dir or (output_dir / "training_figures")
    source_csv = figure_dir / f"{basename}_source_data.csv"
    write_source_data(rows, source_csv)

    metrics = final_metrics(output_dir)
    summary_json = figure_dir / f"{basename}_summary_metrics.json"
    summary_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    plt = setup_matplotlib()
    signal = "#3B6EA8"
    accent = "#C75D4D"
    neutral = "#4D4D4D"
    grid = "#D8D8D8"

    fig = plt.figure(figsize=(7.2, 4.4), constrained_layout=True)
    layout = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 0.82])
    ax_loss = fig.add_subplot(layout[:, 0])
    ax_lr = fig.add_subplot(layout[0, 1])
    ax_summary = fig.add_subplot(layout[1, 1])

    train_steps, train_loss = values_for(rows, "loss")
    eval_steps, eval_loss = values_for(rows, "eval_loss")
    lr_steps, learning_rates = values_for(rows, "learning_rate")

    if train_steps:
        ax_loss.plot(train_steps, train_loss, color=signal, linewidth=1.4, label="train loss")
    if eval_steps:
        ax_loss.plot(eval_steps, eval_loss, color=accent, marker="o", markersize=2.6, linewidth=1.1, label="eval loss")
    ax_loss.set_title("a  Contrastive loss")
    ax_loss.set_xlabel("Optimization step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(axis="y", color=grid, linewidth=0.45)
    ax_loss.legend(loc="best")

    if lr_steps:
        ax_lr.plot(lr_steps, learning_rates, color=neutral, linewidth=1.2)
    ax_lr.set_title("b  Learning-rate schedule")
    ax_lr.set_xlabel("Optimization step")
    ax_lr.set_ylabel("Learning rate")
    ax_lr.grid(axis="y", color=grid, linewidth=0.45)

    ax_summary.axis("off")
    ax_summary.set_title("c  Final metrics", loc="left")
    summary_items = [
        ("train loss", metrics.get("train_loss")),
        ("eval loss", metrics.get("eval_loss")),
        ("train samples/s", metrics.get("train_samples_per_second")),
        ("train steps/s", metrics.get("train_steps_per_second")),
    ]
    y = 0.82
    for label, value in summary_items:
        text = "n/a" if value is None else f"{value:.4g}"
        ax_summary.text(0.02, y, label, transform=ax_summary.transAxes, color=neutral, ha="left", va="center")
        ax_summary.text(0.98, y, text, transform=ax_summary.transAxes, color=neutral, ha="right", va="center")
        y -= 0.18
    ax_summary.text(
        0.02,
        0.08,
        "Source: Hugging Face Trainer log history",
        transform=ax_summary.transAxes,
        color="#777777",
        fontsize=6,
        ha="left",
        va="center",
    )

    written = save_figure(fig, figure_dir / basename, formats=formats, dpi=dpi)
    plt.close(fig)
    return {"figures": written, "source_data": str(source_csv), "summary_metrics": str(summary_json)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-style CLIP training diagnostics figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_clip_coco_infonce.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figure-dir", type=Path, default=None)
    parser.add_argument("--basename", default="clip_training_diagnostics")
    parser.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS), choices=["svg", "pdf", "tiff", "png"])
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args.config, args.output_dir)
    result = plot_training_diagnostics(
        output_dir=output_dir,
        figure_dir=args.figure_dir,
        basename=args.basename,
        formats=args.formats,
        dpi=args.dpi,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
