from __future__ import annotations

import random

import torch

from self_evolving_nn.evolution import EvolutionConfig, mutate_genome, random_genome
from self_evolving_nn.models import build_model_from_genome


def test_random_and_mutated_genomes_are_valid_for_model_building():
    random.seed(1)
    genome = random_genome()
    mutated = mutate_genome(genome)

    assert 1 <= mutated["num_layers"] <= 4
    assert len(mutated["neurons"]) == mutated["num_layers"]
    assert len(mutated["activations"]) == mutated["num_layers"]
    assert len(mutated["dropouts"]) == mutated["num_layers"]
    assert 1e-4 <= mutated["lr"] <= 1e-2

    model = build_model_from_genome(mutated, input_dim=3)
    output = model(torch.randn(5, 3))
    assert output.shape == (5, 1)


def test_quick_config_matches_smoke_test_budget():
    config = EvolutionConfig.quick()
    assert config.population_size == 3
    assert config.generations == 2
    assert config.epochs_per_candidate == 1
