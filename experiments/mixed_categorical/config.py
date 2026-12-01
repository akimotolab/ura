"""Configuration classes for BilevelASNG and CatCMA experiments."""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


@dataclass
class BilevelASNGConfig:
    """Configuration for the BilevelASNG optimizer."""

    # Population sizes
    lambda_x: int = 8
    lambda_y: Optional[int] = None  # Default: 4 + int(3 * log(dim_y))
    n_omega: Optional[int] = None  # Default: 3 * lambda_x

    # Optimization mode
    mode: str = "equal"  # "bilevel", "equal", or "minmax"

    # k selection
    k_selection_method: str = "greedy"  # "greedy" or "boltzmann"
    boltzmann_betamax: float = 20.0
    boltzmann_tmax: int = 20

    # Outer solver (ASNG) settings
    alpha: float = 1.5
    delta_init: float = 1.0
    Delta_max: float = np.inf

    # Inner solver (CMA-ES) settings
    Vymin: float = 1e-4
    Cymax: float = 1e7
    Tmin: int = 10

    # WRA settings
    cmax: int = 1
    tau_thr: float = 0.7
    pn: float = 0.05
    pp: float = 0.4
    p_thr: float = 0.1

    # Early-stopping safeguards (0 = off; see ura.common.EarlyStopGuard)
    min_lower_progress: int = 0
    refine_top: int = 0  # -1 = ceil(lambda_x / 4), the positively weighted candidates
    refine_every: int = 0

    # Termination conditions
    gap_tolerance_x: float = 1e-6
    gap_tolerance_y: float = 1e-6
    gap_window_size_x: int = 500
    gap_window_size_y: int = 9999999
    max_f_calls: int = 1000000
    max_iter: int = 10000000
    max_iter_lower: int = 50

    # Restart settings
    restart: bool = False
    max_restarts: int = 20

    # Ablation
    reset_all: bool = False

    # Target (for convergence check)
    true_upper_min: float = 0.0

    def __post_init__(self):
        # Handle infinity from YAML
        if isinstance(self.Delta_max, str) and self.Delta_max.lower() == "inf":
            self.Delta_max = np.inf


@dataclass
class CatCMAConfig:
    """Configuration for the CatCMA optimizer."""

    # Mode: "cat" (CatCMA), "hr" (HR-CatCMA), "ws" (WS-CatCMA), "icat" (ICatCMA)
    mode: str = "icat"

    # Termination conditions
    max_f_eval: int = 10000000
    gap_tolerance: float = 1e-6
    gap_window_size: int = 500
    true_upper_min: float = 0.0

    # Warm-start settings
    t_freeze_scale: float = 5.0

    # Restart settings
    restart: bool = False
    max_restarts: int = 5

    @property
    def is_proposed(self) -> bool:
        """Whether to use the proposed (high-resolution) parameterization."""
        return self.mode in ("hr", "icat")

    @property
    def flg_warmstart(self) -> bool:
        """Whether to use warm-starting."""
        return self.mode in ("ws", "icat")

    @property
    def method_name(self) -> str:
        """Human-readable method name."""
        return {
            "cat": "CatCMA",
            "hr": "HR-CatCMA",
            "ws": "WS-CatCMA",
            "icat": "ICatCMA",
        }[self.mode]


@dataclass
class ExperimentConfig:
    """Configuration for running experiments."""

    # Optimizer selection: "asng" or "catcma"
    optimizer: str = "asng"

    # Random seeds
    seed: int = 0
    matrix_seed: int = 1

    # Problem dimensions
    dim_cat: int = 5
    dim_cont: int = 5

    # Test problem selection
    anisotropy: list[str] = field(default_factory=lambda: ["identity", "RE", "RE-illcond"])
    type: list[int] = field(default_factory=lambda: [1, 2, 3])
    mapping: list[str] = field(default_factory=lambda: ["affine", "tanh", "quad", "exp"])
    func_alpha: list[int] = field(default_factory=list)  # Empty means use defaults per type

    # Output
    output_dir: Optional[str] = None

    # Logging (ASNG only)
    tb_log_level: Optional[str] = None  # None, "upper", or "full"


@dataclass
class Config:
    """Combined configuration for experiments."""

    bilevel_asng: BilevelASNGConfig = field(default_factory=BilevelASNGConfig)
    catcma: CatCMAConfig = field(default_factory=CatCMAConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load configuration from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        bilevel_data = data.get("bilevel_asng", {})
        catcma_data = data.get("catcma", {})
        experiment_data = data.get("experiment", {})

        return cls(
            bilevel_asng=BilevelASNGConfig(**bilevel_data),
            catcma=CatCMAConfig(**catcma_data),
            experiment=ExperimentConfig(**experiment_data),
        )

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file."""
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
        **kwargs,
    ) -> "Config":
        """Create a new config with specific overrides."""
        new_config = copy.deepcopy(self)

        if seed is not None:
            new_config.experiment.seed = seed
        if output_dir is not None:
            new_config.experiment.output_dir = output_dir

        # Apply any additional overrides
        for key, value in kwargs.items():
            if hasattr(new_config.experiment, key):
                setattr(new_config.experiment, key, value)
            elif hasattr(new_config.bilevel_asng, key):
                setattr(new_config.bilevel_asng, key, value)
            elif hasattr(new_config.catcma, key):
                setattr(new_config.catcma, key, value)

        return new_config
