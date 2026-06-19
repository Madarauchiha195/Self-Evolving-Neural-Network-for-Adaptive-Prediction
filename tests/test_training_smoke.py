from __future__ import annotations

import pandas as pd

from self_evolving_nn.data import prepare_data
from self_evolving_nn.evolution import EvolutionConfig, run_evolution
from self_evolving_nn.models import BaselineNN, count_parameters
from self_evolving_nn.training import evaluate_model, make_loader, set_seed, train_model


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment": [f"s{i}" for i in range(40)],
            "channel": ["x"] * 40,
            "train": [1] * 30 + [0] * 10,
            "mean": [float(i % 7) for i in range(40)],
            "std": [float((i % 5) + 1) for i in range(40)],
            "peaks": [float(i % 3) for i in range(40)],
            "anomaly": [i % 2 for i in range(40)],
        }
    )


def test_baseline_training_smoke():
    prepared = prepare_data(_df(), validation_size=0.2, seed=4)
    set_seed(4)
    model = BaselineNN(input_dim=prepared.X_train.shape[1])
    loader = make_loader(prepared.X_train, prepared.y_train, batch_size=8, shuffle=True)
    losses = train_model(model, loader, epochs=1, learning_rate=1e-3, y_train=prepared.y_train)
    metrics = evaluate_model(model, prepared.X_test, prepared.y_test)

    assert len(losses) == 1
    assert count_parameters(model) > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0


def test_evolution_quick_smoke(tmp_path):
    prepared = prepare_data(_df(), validation_size=0.2, seed=5)
    result = run_evolution(prepared, tmp_path, config=EvolutionConfig.quick())

    assert (tmp_path / "best_model.pt").exists()
    assert (tmp_path / "best_genome.json").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "evolution_log.csv").exists()
    assert result["best_genome"]["num_layers"] >= 1
