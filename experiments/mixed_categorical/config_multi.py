"""Configuration for multi-category experiments (K >= 2 categories per variable)."""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from config import BilevelASNGConfig, CatCMAConfig


@dataclass
class MultiCatExperimentConfig:
    """Configuration for running multi-category experiments."""

    # Optimizer selection: "asng" or "catcma"
    optimizer: str = "catcma"

    # Random seeds
    seed: int = 0
    matrix_seed: int = 1

    # Problem dimensions
    dim_cat: int = 3
    dim_cont: int = 3
    cat_k: int = 3  # Number of categories per variable (must be >= 2)

    # Test problem selection
    anisotropy: list[str] = field(default_factory=lambda: ["identity", "RE", "RE-illcond"])
    mapping: list[str] = field(default_factory=lambda: ["affine", "tanh", "quad", "exp"])
    func_alpha: list[int] = field(default_factory=list)  # Empty means use defaults

    # Output
    output_dir: Optional[str] = None

    # Logging (ASNG only)
    tb_log_level: Optional[str] = None  # None, "upper", or "full"


@dataclass
class MultiCatConfig:
    """Combined configuration for multi-category experiments."""

    bilevel_asng: BilevelASNGConfig = field(default_factory=BilevelASNGConfig)
    catcma: CatCMAConfig = field(default_factory=CatCMAConfig)
    experiment: MultiCatExperimentConfig = field(default_factory=MultiCatExperimentConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MultiCatConfig":
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        bilevel_data = data.get("bilevel_asng", {})
        catcma_data = data.get("catcma", {})
        experiment_data = data.get("experiment", {})

        return cls(
            bilevel_asng=BilevelASNGConfig(**bilevel_data),
            catcma=CatCMAConfig(**catcma_data),
            experiment=MultiCatExperimentConfig(**experiment_data),
        )

    def to_yaml(self, path: str | Path) -> None:
        bilevel_dict = {}
        for k, v in self.bilevel_asng.__dict__.items():
            if isinstance(v, float) and np.isinf(v):
                bilevel_dict[k] = "inf"
            else:
                bilevel_dict[k] = v

        data = {
            "bilevel_asng": bilevel_dict,
            "catcma": self.catcma.__dict__,
            "experiment": self.experiment.__dict__,
        }
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def with_overrides(
        self,
        seed: Optional[int] = None,
        output_dir: Optional[str] = None,
    ) -> "MultiCatConfig":
        new_config = copy.deepcopy(self)
        if seed is not None:
            new_config.experiment.seed = seed
        if output_dir is not None:
            new_config.experiment.output_dir = output_dir
        return new_config
