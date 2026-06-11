import json
from pathlib import Path

import pytest

from scripts.plot_training_curves import plot_training_diagnostics


def test_plot_training_diagnostics_writes_figures_and_source_data(tmp_path):
    output_dir = tmp_path / "model"
    output_dir.mkdir()
    (output_dir / "trainer_state.json").write_text(
        json.dumps(
            {
                "log_history": [
                    {"loss": 2.4, "learning_rate": 1e-6, "epoch": 0.1, "step": 50},
                    {"loss": 2.1, "learning_rate": 8e-7, "epoch": 0.2, "step": 100},
                    {"eval_loss": 1.9, "epoch": 0.2, "step": 100},
                ]
            }
        ),
        encoding="utf-8",
    )
    (output_dir / "train_results.json").write_text(
        json.dumps({"train_loss": 2.0, "train_samples_per_second": 12.5}),
        encoding="utf-8",
    )
    (output_dir / "eval_results.json").write_text(json.dumps({"eval_loss": 1.9}), encoding="utf-8")

    result = plot_training_diagnostics(output_dir=output_dir, formats=("svg", "png"), dpi=120)

    assert len(result["figures"]) == 2
    for path in result["figures"]:
        assert path.endswith((".svg", ".png"))
        assert Path(path).exists()
    assert (output_dir / "training_figures" / "clip_training_diagnostics_source_data.csv").exists()
    assert (output_dir / "training_figures" / "clip_training_diagnostics_summary_metrics.json").exists()


def test_plot_training_diagnostics_explains_missing_trainer_state(tmp_path):
    output_dir = tmp_path / "model"
    output_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="Training state not found"):
        plot_training_diagnostics(output_dir=output_dir, formats=("png",), dpi=120)
