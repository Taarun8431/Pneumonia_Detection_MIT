"""Typed configuration loader following Dependency Inversion Principle."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import yaml


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    seed: int
    num_classes: int
    classes: List[str]


@dataclass(frozen=True)
class PathsConfig:
    raw_dataset_dir: Path
    clean_dataset_dir: Path
    models_dir: Path
    reports_dir: Path


@dataclass(frozen=True)
class DataConfig:
    image_size: int
    inception_size: int
    num_workers: int
    split_ratios: Dict[str, float]


@dataclass(frozen=True)
class AugmentationConfig:
    horizontal_flip_p: float
    rotation_degrees: float
    brightness_jitter: float
    contrast_jitter: float
    cutmix_alpha: float
    mixup_alpha: float
    mix_prob: float
    cutmix_switch_prob: float


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    weight_decay: float
    epochs: int
    early_stopping_patience: int
    use_amp: bool
    label_smoothing: float
    clinical_class_weights: Dict[str, float]


@dataclass(frozen=True)
class TriageConfig:
    uncertainty_entropy_threshold: float
    uncertainty_margin_threshold: float
    tier_mapping: Dict[str, List[str]]
    penalty_matrix: Dict[str, List[int]]


@dataclass(frozen=True)
class AppConfig:
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    augmentation: AugmentationConfig
    training: TrainingConfig
    triage: TriageConfig


def _resolve_path(raw_path: str, project_root: Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (project_root / p).resolve()


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate YAML configuration into immutable dataclasses."""
    project_root = Path(__file__).resolve().parents[2]
    if config_path is None:
        config_path = project_root / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return AppConfig(
        project=ProjectConfig(**raw["project"]),
        paths=PathsConfig(
            raw_dataset_dir=_resolve_path(raw["paths"]["raw_dataset_dir"], project_root),
            clean_dataset_dir=_resolve_path(raw["paths"]["clean_dataset_dir"], project_root),
            models_dir=_resolve_path(raw["paths"]["models_dir"], project_root),
            reports_dir=_resolve_path(raw["paths"]["reports_dir"], project_root),
        ),
        data=DataConfig(**raw["data"]),
        augmentation=AugmentationConfig(**raw["augmentation"]),
        training=TrainingConfig(**raw["training"]),
        triage=TriageConfig(**raw["triage"]),
    )
