from __future__ import annotations

import copy
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from self_evolving_nn.artifacts import ensure_dir, save_json
from self_evolving_nn.data import PreparedData
from self_evolving_nn.models import ACTIVATIONS, build_model_from_genome, count_parameters
from self_evolving_nn.training import evaluate_model, make_loader, set_seed, train_model

NEURON_CHOICES = (16, 32, 64, 128)
DROPOUT_CHOICES = (0.0, 0.1, 0.2, 0.3)
PARAM_PENALTY = 1e-6


@dataclass(frozen=True)
class EvolutionConfig:
    population_size: int = 10
    generations: int = 20
    elite_count: int = 2
    epochs_per_candidate: int = 3
    final_epochs: int = 15
    batch_size: int = 32
    seed: int = 42

    @classmethod
    def quick(cls) -> "EvolutionConfig":
        return cls(population_size=3, generations=2, elite_count=1, epochs_per_candidate=1, final_epochs=1)


def random_genome() -> dict:
    num_layers = random.choice([1, 2, 3, 4])
    return {
        "num_layers": num_layers,
        "neurons": [random.choice(NEURON_CHOICES) for _ in range(num_layers)],
        "activations": [random.choice(ACTIVATIONS) for _ in range(num_layers)],
        "dropouts": [random.choice(DROPOUT_CHOICES) for _ in range(num_layers)],
        "lr": 10 ** random.uniform(-4, -2),
    }


def validate_genome(genome: dict) -> None:
    num_layers = int(genome["num_layers"])
    if not 1 <= num_layers <= 4:
        raise ValueError("num_layers must be between 1 and 4")
    for key in ("neurons", "activations", "dropouts"):
        if len(genome[key]) != num_layers:
            raise ValueError(f"{key} length must equal num_layers")
    if not 1e-4 <= float(genome["lr"]) <= 1e-2:
        raise ValueError("lr must be between 1e-4 and 1e-2")


def mutate_genome(genome: dict) -> dict:
    new = copy.deepcopy(genome)
    choice = random.choice(["layer", "neurons", "activation", "dropout", "lr"])

    if choice == "layer":
        can_add = new["num_layers"] < 4
        can_remove = new["num_layers"] > 1
        if can_add and (not can_remove or random.random() < 0.5):
            new["num_layers"] += 1
            new["neurons"].append(random.choice(NEURON_CHOICES))
            new["activations"].append(random.choice(ACTIVATIONS))
            new["dropouts"].append(random.choice(DROPOUT_CHOICES))
        elif can_remove:
            new["num_layers"] -= 1
            new["neurons"].pop()
            new["activations"].pop()
            new["dropouts"].pop()
    elif choice == "neurons":
        idx = random.randrange(new["num_layers"])
        new["neurons"][idx] = random.choice(NEURON_CHOICES)
    elif choice == "activation":
        idx = random.randrange(new["num_layers"])
        new["activations"][idx] = random.choice(ACTIVATIONS)
    elif choice == "dropout":
        idx = random.randrange(new["num_layers"])
        new["dropouts"][idx] = random.choice(DROPOUT_CHOICES)
    elif choice == "lr":
        new["lr"] = 10 ** random.uniform(-4, -2)

    validate_genome(new)
    return new


def evaluate_genome(
    genome: dict,
    prepared: PreparedData,
    *,
    config: EvolutionConfig,
    input_dim: int,
    candidate_seed: int,
    device: str = "cpu",
) -> dict:
    validate_genome(genome)
    set_seed(candidate_seed)
    model = build_model_from_genome(genome, input_dim=input_dim)
    train_loader = make_loader(prepared.X_train, prepared.y_train, batch_size=config.batch_size, shuffle=True)
    train_model(
        model,
        train_loader,
        epochs=config.epochs_per_candidate,
        learning_rate=float(genome["lr"]),
        y_train=prepared.y_train,
        device=device,
    )
    metrics = evaluate_model(model, prepared.X_val, prepared.y_val, batch_size=config.batch_size, device=device)
    param_count = count_parameters(model)
    fitness = float(metrics["f1"] or 0.0) - PARAM_PENALTY * param_count
    return {
        "fitness": fitness,
        "param_count": param_count,
        **metrics,
    }


def run_evolution(prepared: PreparedData, output_dir: Path, *, config: EvolutionConfig, device: str = "cpu") -> dict:
    ensure_dir(output_dir)
    set_seed(config.seed)
    random.seed(config.seed)
    input_dim = prepared.X_train.shape[1]
    population = [random_genome() for _ in range(config.population_size)]
    history_rows: list[dict] = []
    best_record: dict | None = None

    for generation in range(config.generations):
        evaluated = []
        for candidate_idx, genome in enumerate(population):
            metrics = evaluate_genome(
                genome,
                prepared,
                config=config,
                input_dim=input_dim,
                candidate_seed=config.seed + generation * 1000 + candidate_idx,
                device=device,
            )
            record = {
                "generation": generation,
                "candidate": candidate_idx,
                "genome": copy.deepcopy(genome),
                **metrics,
            }
            evaluated.append(record)
            history_rows.append(record)
            if best_record is None or record["fitness"] > best_record["fitness"]:
                best_record = copy.deepcopy(record)

        evaluated.sort(key=lambda row: row["fitness"], reverse=True)
        elites = [copy.deepcopy(row["genome"]) for row in evaluated[: config.elite_count]]
        next_population = elites.copy()
        while len(next_population) < config.population_size:
            parent = random.choice(elites)
            next_population.append(mutate_genome(parent))
        population = next_population

    if best_record is None:
        raise RuntimeError("Evolution did not evaluate any genomes.")

    best_genome = copy.deepcopy(best_record["genome"])
    set_seed(config.seed)
    best_model = build_model_from_genome(best_genome, input_dim=input_dim)
    train_loader = make_loader(prepared.X_train, prepared.y_train, batch_size=config.batch_size, shuffle=True)
    train_model(
        best_model,
        train_loader,
        epochs=config.final_epochs,
        learning_rate=float(best_genome["lr"]),
        y_train=prepared.y_train,
        device=device,
    )
    test_metrics = evaluate_model(best_model, prepared.X_test, prepared.y_test, batch_size=config.batch_size, device=device)
    test_metrics["param_count"] = count_parameters(best_model)
    torch.save(best_model.state_dict(), output_dir / "best_model.pt")
    save_json(best_genome, output_dir / "best_genome.json")
    save_json(test_metrics, output_dir / "metrics.json")
    _write_history(history_rows, output_dir / "evolution_log.csv")
    _write_fitness_plot(history_rows, output_dir / "fitness_progress.png")
    return {"best_genome": best_genome, "metrics": test_metrics, "history": history_rows}


def _write_history(rows: list[dict], path: Path) -> None:
    ensure_dir(path.parent)
    fieldnames = [
        "generation",
        "candidate",
        "fitness",
        "accuracy",
        "f1",
        "roc_auc",
        "loss",
        "param_count",
        "genome",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = {key: row.get(key) for key in fieldnames}
            output["genome"] = json.dumps(row["genome"], sort_keys=True)
            writer.writerow(output)


def _write_fitness_plot(rows: list[dict], path: Path) -> None:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_generation: dict[int, float] = {}
    for row in rows:
        generation = int(row["generation"])
        by_generation[generation] = max(by_generation.get(generation, -np.inf), float(row["fitness"]))

    generations = sorted(by_generation)
    values = [by_generation[generation] for generation in generations]
    plt.figure(figsize=(8, 4.5))
    plt.plot(generations, values, marker="o")
    plt.xlabel("Generation")
    plt.ylabel("Best validation fitness")
    plt.title("Evolution Progress")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
