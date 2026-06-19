from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(X: np.ndarray, y: np.ndarray, *, batch_size: int, shuffle: bool) -> DataLoader:
    tensor_dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(tensor_dataset, batch_size=batch_size, shuffle=shuffle)


def _pos_weight(y: Iterable[float]) -> torch.Tensor | None:
    y_array = np.asarray(list(y), dtype=np.float32)
    positives = float((y_array == 1).sum())
    negatives = float((y_array == 0).sum())
    if positives <= 0 or negatives <= 0:
        return None
    return torch.tensor([negatives / positives], dtype=torch.float32)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    y_train: np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> list[float]:
    model.to(device)
    pos_weight = _pos_weight(y_train) if y_train is not None else None
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(-1)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            batch_count += 1
        losses.append(epoch_loss / max(batch_count, 1))
    return losses


def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> dict[str, float | None]:
    loader = make_loader(X, y, batch_size=batch_size, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()
    model.to(device)
    model.eval()
    all_logits: list[np.ndarray] = []
    total_loss = 0.0
    batch_count = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch).squeeze(-1)
            total_loss += float(criterion(logits, y_batch).item())
            batch_count += 1
            all_logits.append(logits.detach().cpu().numpy())

    logits_np = np.concatenate(all_logits).reshape(-1)
    probabilities = 1.0 / (1.0 + np.exp(-logits_np))
    predictions = (probabilities >= 0.5).astype(int)
    y_int = y.astype(int)

    metrics: dict[str, float | None] = {
        "loss": total_loss / max(batch_count, 1),
        "accuracy": float(accuracy_score(y_int, predictions)),
        "f1": float(f1_score(y_int, predictions, zero_division=0)),
        "roc_auc": None,
    }
    if len(np.unique(y_int)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_int, probabilities))
    return metrics
