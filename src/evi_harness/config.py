from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"


@dataclass(frozen=True)
class BudgetTierConfig:
    name: str
    max_turns: int
    retrieve_k: int
    context_k: int
    s1_stop_threshold: float
    s1_continue_threshold: float
    require_all_subgoals_covered: bool = True


@dataclass(frozen=True)
class BudgetGuardConfig:
    allow_paid_remote_api: bool = False
    max_usd_per_run: float = 0.0


@dataclass(frozen=True)
class HarnessConfig:
    project_name: str
    data_root: Path
    decrypted_dataset: Path
    passage_bm25_index: Path
    doc_bm25_index: Path
    dense_index_dir: Path
    qrel_evidence: Path
    qrel_gold: Path
    cache_db_path: Path
    splits_dir: Path
    runs_dir: Path
    random_seed: int
    budget_tiers: Dict[str, BudgetTierConfig] = field(default_factory=dict)
    budget_guard: BudgetGuardConfig = field(default_factory=BudgetGuardConfig)

    def get_tier(self, tier_name: str) -> BudgetTierConfig:
        if tier_name not in self.budget_tiers:
            raise KeyError(
                f"Unknown budget tier {tier_name!r}. Available: {sorted(self.budget_tiers)}"
            )
        return self.budget_tiers[tier_name]


def _reroot_if_env(raw_path: str, old_root: Path, new_root: Path) -> Path:
    p = Path(raw_path)
    if new_root == old_root:
        return p
    try:
        rel = p.relative_to(old_root)
        return new_root / rel
    except ValueError:
        return p


def load_config(path: str | Path | None = None) -> HarnessConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    tiers = {
        name: BudgetTierConfig(name=name, **params)
        for name, params in raw["budget_tiers"].items()
    }
    guard = BudgetGuardConfig(**raw.get("budget_guard", {}))

    orig_data_root = Path(raw["data_root"])
    env_data_root = os.environ.get("EVI_DATA_ROOT", "").strip()
    data_root = Path(env_data_root) if env_data_root else orig_data_root

    doc_bm25_raw = raw.get("doc_bm25_index", str(orig_data_root / "indexes" / "bm25"))
    dense_idx_raw = raw.get(
        "dense_index_dir",
        str(orig_data_root / "downloads" / "indexes" / "qwen3-embedding-0.6b"),
    )

    cache_db = Path(os.environ.get("EVI_CACHE_DB", "").strip() or raw["cache_db_path"])
    runs_dir = Path(os.environ.get("EVI_RUNS_DIR", "").strip() or raw["runs_dir"])
    splits_dir = Path(os.environ.get("EVI_SPLITS_DIR", "").strip() or raw["splits_dir"])

    return HarnessConfig(
        project_name=raw["project_name"],
        data_root=data_root,
        decrypted_dataset=_reroot_if_env(raw["decrypted_dataset"], orig_data_root, data_root),
        passage_bm25_index=_reroot_if_env(raw["passage_bm25_index"], orig_data_root, data_root),
        doc_bm25_index=_reroot_if_env(doc_bm25_raw, orig_data_root, data_root),
        dense_index_dir=_reroot_if_env(dense_idx_raw, orig_data_root, data_root),
        qrel_evidence=_reroot_if_env(raw["qrel_evidence"], orig_data_root, data_root),
        qrel_gold=_reroot_if_env(raw["qrel_gold"], orig_data_root, data_root),
        cache_db_path=cache_db,
        splits_dir=splits_dir,
        runs_dir=runs_dir,
        random_seed=int(raw.get("random_seed", 20260715)),
        budget_tiers=tiers,
        budget_guard=guard,
    )
