"""Configuration for the published experimental protocol."""

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Optional

import yaml


VARIANTS = (
    "prove", "explicit-metric", "no-prim", "no-video-loss", "no-text-loss",
    "no-rank-loss", "correctness-only", "no-null", "no-order", "hard-argmax",
)
MATCHERS = ("soft_row_null", "ordered_dp", "monotonic_crf")
SPLITS = ("val", "test", "seen1906", "unseen719")
PROTOCOLS = ("official", "held-out")


@dataclass(frozen=True)
class Config:
    data_root: str = "EgoMe"
    annotation_dir: str = "Annotation/converted"
    split_dir: str = "Annotation/prove_splits"
    ego_feature_dir: str = "Ego/Feature/tsp_cliplen16_stride1_fps20"
    exo_feature_dir: str = "Exo/Feature/tsp_cliplen16_stride1_fps20"
    ego_text_dir: Optional[str] = "Ego/sentence_feature/bge-base-zh-v1.5"
    exo_text_dir: Optional[str] = "Exo/sentence_feature/bge-base-zh-v1.5"
    vocabulary: Optional[str] = None
    feature_dim: int = 512
    text_dim: int = 768
    feature_stride: int = 4
    feature_length: int = 200
    hidden_dim: int = 512
    num_queries: int = 20
    enc_layers: int = 2
    dec_layers: int = 2
    num_feature_levels: int = 4
    nheads: int = 8
    transformer_ff_dim: int = 2048
    transformer_dropout: float = 0.1
    lora_rank: int = 8
    lora_dropout: float = 0.1
    prim_beta_init: float = -1.0
    vocab_size: int = 4721
    max_caption_len: int = 30
    caption_dropout: float = 0.4
    pair_noise: float = 0.05
    order_weight: float = 0.5
    dvc_focal_alpha: float = 0.75
    dvc_focal_gamma: float = 1.0
    correctness_weight: float = 2.0
    error_weight: float = 4.0
    rank_weight: float = 0.25
    rank_margin: float = 0.2
    rank_negatives: int = 8
    video_weight: float = 0.25
    text_weight: float = 0.1
    text_temperature: float = 0.07
    batch_size: int = 16
    eval_batch_size: int = 16
    workers: int = 1
    epochs: int = 50
    early_stop: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 5e-4
    warmup: float = 0.05
    grad_clip: float = 100.0
    seed: int = 44

    def data_path(self, name):
        value = getattr(self, name)
        return Path(self.data_root) / value if value is not None else None

    @property
    def vocabulary_path(self):
        return self.data_path("vocabulary") or Path(__file__).parent / "data" / "resources" / "vocabulary_egome.json"


def load_config(path=None, data_root=None, seed=None):
    config = Config()
    if path is not None:
        path = Path(path).resolve()
        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(values, dict):
            raise ValueError("The configuration must be a YAML mapping.")
        unknown = set(values) - {field.name for field in fields(Config)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        config = replace(config, **values)
    root = Path(data_root).expanduser().resolve() if data_root is not None else (
        (path.parent if path is not None else Path.cwd()) / Path(config.data_root).expanduser()
    ).resolve()
    return replace(config, data_root=str(root), seed=config.seed if seed is None else seed)


def assignment_method(variant, matcher=None):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    if matcher is not None:
        if variant != "prove" or matcher not in MATCHERS:
            raise ValueError("Inference matcher overrides require the standard PROVE checkpoint.")
        return matcher
    return {
        "explicit-metric": "explicit_metric",
        "correctness-only": "correctness_only",
        "no-null": "soft_row_no_null",
        "hard-argmax": "hard_argmax",
    }.get(variant, "soft_row_null")


def add_config_arguments(parser):
    template = Path(__file__).resolve().parents[1] / "configs" / "prove.yaml"
    parser.add_argument("--config", type=Path, default=template, help="Standard PROVE YAML template.")
    parser.add_argument("--data-root", type=Path, help="Root of the EgoMe assets.")
    parser.add_argument("--annotation-dir", help="Converted annotations, relative to the data root or absolute.")
    parser.add_argument("--split-dir", help="Generated splits, relative to the data root or absolute.")
    parser.add_argument("--seed", type=int, help="Random seed. The template uses 44.")


def config_from_args(args):
    config = load_config(args.config, args.data_root, args.seed)
    overrides = {
        name: getattr(args, name) for name in ("annotation_dir", "split_dir")
        if getattr(args, name) is not None
    }
    return replace(config, **overrides)
