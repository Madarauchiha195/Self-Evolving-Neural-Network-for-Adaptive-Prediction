from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from self_evolving_nn.artifacts import DATA_DIR, ensure_dir, save_json

DATASET_URL = "https://zenodo.org/records/12588359/files/dataset.csv?download=1"
SEGMENTS_URL = "https://zenodo.org/records/12588359/files/segments.csv?download=1"
TARGET_COLUMN = "anomaly"
ID_COLUMNS = {"segment", "channel", "train"}


@dataclass(frozen=True)
class PreparedData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_columns: list[str]
    scaler: StandardScaler


def download_file(url: str, destination: Path) -> Path:
    ensure_dir(destination.parent)
    with urllib.request.urlopen(url, timeout=60) as response:
        with destination.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    return destination


def download_opssat(data_dir: Path = DATA_DIR, include_segments: bool = False) -> dict[str, Path]:
    ensure_dir(data_dir)
    outputs = {"dataset": download_file(DATASET_URL, data_dir / "dataset.csv")}
    if include_segments:
        outputs["segments"] = download_file(SEGMENTS_URL, data_dir / "segments.csv")
    return outputs


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in {path}")
    return df


def _safe_stratify(labels: Iterable[int]) -> np.ndarray | None:
    labels_array = np.asarray(list(labels))
    unique, counts = np.unique(labels_array, return_counts=True)
    if len(unique) < 2 or counts.min() < 2:
        return None
    return labels_array


def feature_columns_for(df: pd.DataFrame) -> list[str]:
    candidates = [col for col in df.columns if col != TARGET_COLUMN and col not in ID_COLUMNS]
    numeric = df[candidates].apply(pd.to_numeric, errors="coerce")
    return [col for col in numeric.columns if not numeric[col].isna().all()]


def _features_and_target(df: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def prepare_data(
    df: pd.DataFrame,
    *,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 42,
) -> PreparedData:
    feature_columns = feature_columns_for(df)
    if not feature_columns:
        raise ValueError("No numeric feature columns were found.")

    if "train" in df.columns:
        train_source = df[df["train"] == 1].copy()
        test_df = df[df["train"] == 0].copy()
        if train_source.empty or test_df.empty:
            raise ValueError("The dataset 'train' column must contain both train=1 and train=0 rows.")
        train_df, val_df = train_test_split(
            train_source,
            test_size=validation_size,
            random_state=seed,
            stratify=_safe_stratify(train_source[TARGET_COLUMN]),
        )
    else:
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=_safe_stratify(df[TARGET_COLUMN]),
        )
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=validation_size,
            random_state=seed,
            stratify=_safe_stratify(train_val_df[TARGET_COLUMN]),
        )

    X_train_df, y_train = _features_and_target(train_df, feature_columns)
    X_val_df, y_val = _features_and_target(val_df, feature_columns)
    X_test_df, y_test = _features_and_target(test_df, feature_columns)
    fill_values = X_train_df.median(numeric_only=True).fillna(0.0)
    X_train_df = X_train_df.fillna(fill_values).fillna(0.0)
    X_val_df = X_val_df.fillna(fill_values).fillna(0.0)
    X_test_df = X_test_df.fillna(fill_values).fillna(0.0)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df).astype(np.float32)
    X_val = scaler.transform(X_val_df).astype(np.float32)
    X_test = scaler.transform(X_test_df).astype(np.float32)

    return PreparedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train.to_numpy(dtype=np.float32),
        y_val=y_val.to_numpy(dtype=np.float32),
        y_test=y_test.to_numpy(dtype=np.float32),
        feature_columns=feature_columns,
        scaler=scaler,
    )


def save_preprocessing(prepared: PreparedData, output_dir: Path) -> None:
    ensure_dir(output_dir)
    joblib.dump(prepared.scaler, output_dir / "scaler.joblib")
    save_json({"feature_columns": prepared.feature_columns}, output_dir / "feature_columns.json")
