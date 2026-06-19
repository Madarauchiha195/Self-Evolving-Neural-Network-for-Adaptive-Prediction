from __future__ import annotations

import numpy as np
import pandas as pd

from self_evolving_nn.data import prepare_data


def synthetic_df(rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    anomaly = np.array([0, 1] * (rows // 2), dtype=int)
    train = np.ones(rows, dtype=int)
    train[-20:] = 0
    return pd.DataFrame(
        {
            "segment": [f"s{i}" for i in range(rows)],
            "channel": ["a"] * rows,
            "train": train,
            "mean": rng.normal(size=rows),
            "std": rng.uniform(0.1, 1.0, size=rows),
            "peaks": rng.integers(0, 5, size=rows),
            "anomaly": anomaly,
        }
    )


def test_prepare_data_uses_train_column_and_preserves_features():
    prepared = prepare_data(synthetic_df(), validation_size=0.25, seed=3)

    assert prepared.X_train.shape[1] == 3
    assert prepared.X_val.shape[1] == 3
    assert prepared.X_test.shape[1] == 3
    assert prepared.feature_columns == ["mean", "std", "peaks"]
    assert len(prepared.y_test) == 20
    assert np.allclose(prepared.X_train.mean(axis=0), 0.0, atol=1e-6)
