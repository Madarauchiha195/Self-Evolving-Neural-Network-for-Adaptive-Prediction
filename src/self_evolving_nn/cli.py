from __future__ import annotations

import argparse
from pathlib import Path

import torch

from self_evolving_nn.artifacts import ARTIFACTS_DIR, DATA_DIR, publish_latest, save_json, timestamped_run_dir
from self_evolving_nn.data import download_opssat, load_dataset, prepare_data, save_preprocessing
from self_evolving_nn.evolution import EvolutionConfig, run_evolution
from self_evolving_nn.models import BaselineNN, count_parameters
from self_evolving_nn.training import evaluate_model, make_loader, set_seed, train_model


def _device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def cmd_download_data(args: argparse.Namespace) -> None:
    outputs = download_opssat(Path(args.data_dir), include_segments=args.include_segments)
    for name, path in outputs.items():
        print(f"Downloaded {name}: {path}")


def cmd_train_baseline(args: argparse.Namespace) -> None:
    device = _device(args.device)
    df = load_dataset(Path(args.dataset))
    prepared = prepare_data(df, validation_size=args.validation_size, seed=args.seed)
    run_dir = timestamped_run_dir("baseline", Path(args.artifacts_dir))
    save_preprocessing(prepared, run_dir)

    set_seed(args.seed)
    model = BaselineNN(input_dim=prepared.X_train.shape[1])
    loader = make_loader(prepared.X_train, prepared.y_train, batch_size=args.batch_size, shuffle=True)
    train_model(
        model,
        loader,
        epochs=args.epochs,
        learning_rate=args.lr,
        y_train=prepared.y_train,
        device=device,
    )
    metrics = evaluate_model(model, prepared.X_test, prepared.y_test, batch_size=args.batch_size, device=device)
    metrics["param_count"] = count_parameters(model)
    torch.save(model.state_dict(), run_dir / "baseline_model.pt")
    save_json(metrics, run_dir / "baseline_metrics.json")
    publish_latest(run_dir, Path(args.artifacts_dir))
    print(f"Baseline metrics: {metrics}")
    print(f"Artifacts: {run_dir}")


def cmd_evolve(args: argparse.Namespace) -> None:
    device = _device(args.device)
    df = load_dataset(Path(args.dataset))
    prepared = prepare_data(df, validation_size=args.validation_size, seed=args.seed)
    run_dir = timestamped_run_dir("evolution", Path(args.artifacts_dir))
    save_preprocessing(prepared, run_dir)

    if args.quick:
        config = EvolutionConfig.quick()
        config = EvolutionConfig(
            population_size=config.population_size,
            generations=config.generations,
            elite_count=config.elite_count,
            epochs_per_candidate=config.epochs_per_candidate,
            final_epochs=config.final_epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        config = EvolutionConfig(
            population_size=args.population_size,
            generations=args.generations,
            elite_count=args.elite_count,
            epochs_per_candidate=args.epochs_per_candidate,
            final_epochs=args.final_epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    result = run_evolution(prepared, run_dir, config=config, device=device)
    publish_latest(run_dir, Path(args.artifacts_dir))
    print(f"Best genome: {result['best_genome']}")
    print(f"Evolved metrics: {result['metrics']}")
    print(f"Artifacts: {run_dir}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from self_evolving_nn.artifacts import load_json
    from self_evolving_nn.models import build_model_from_genome

    artifact_dir = Path(args.artifacts_dir)
    dataset = Path(args.dataset)
    df = load_dataset(dataset)
    prepared = prepare_data(df, validation_size=args.validation_size, seed=args.seed)
    genome = load_json(artifact_dir / "best_genome.json")
    model = build_model_from_genome(genome, input_dim=prepared.X_train.shape[1])
    model.load_state_dict(torch.load(artifact_dir / "best_model.pt", map_location="cpu"))
    metrics = evaluate_model(model, prepared.X_test, prepared.y_test, batch_size=args.batch_size)
    metrics["param_count"] = count_parameters(model)
    print(f"Evaluation metrics: {metrics}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Self-evolving neural network workflow.")
    parser.add_argument("--version", action="version", version="self-evolving-nn 0.1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download-data", help="Download OPSSAT-AD CSV data.")
    download.add_argument("--data-dir", default=str(DATA_DIR))
    download.add_argument("--include-segments", action="store_true")
    download.set_defaults(func=cmd_download_data)

    baseline = subparsers.add_parser("train-baseline", help="Train the fixed MLP baseline.")
    baseline.add_argument("--dataset", default=str(DATA_DIR / "dataset.csv"))
    baseline.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    baseline.add_argument("--epochs", type=int, default=15)
    baseline.add_argument("--batch-size", type=int, default=32)
    baseline.add_argument("--lr", type=float, default=1e-3)
    baseline.add_argument("--validation-size", type=float, default=0.2)
    baseline.add_argument("--seed", type=int, default=42)
    baseline.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    baseline.set_defaults(func=cmd_train_baseline)

    evolve = subparsers.add_parser("evolve", help="Run evolutionary architecture search.")
    evolve.add_argument("--dataset", default=str(DATA_DIR / "dataset.csv"))
    evolve.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    evolve.add_argument("--quick", action="store_true", help="Use tiny settings for smoke testing.")
    evolve.add_argument("--population-size", type=int, default=10)
    evolve.add_argument("--generations", type=int, default=20)
    evolve.add_argument("--elite-count", type=int, default=2)
    evolve.add_argument("--epochs-per-candidate", type=int, default=3)
    evolve.add_argument("--final-epochs", type=int, default=15)
    evolve.add_argument("--batch-size", type=int, default=32)
    evolve.add_argument("--validation-size", type=float, default=0.2)
    evolve.add_argument("--seed", type=int, default=42)
    evolve.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evolve.set_defaults(func=cmd_evolve)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate artifacts/latest best model.")
    evaluate.add_argument("--dataset", default=str(DATA_DIR / "dataset.csv"))
    evaluate.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR / "latest"))
    evaluate.add_argument("--batch-size", type=int, default=256)
    evaluate.add_argument("--validation-size", type=float, default=0.2)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
