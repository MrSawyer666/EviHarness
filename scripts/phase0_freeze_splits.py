#!/usr/bin/env python3
"""Freeze deterministic, non-overlapping BrowseComp-Plus splits (smoke10 / dev100 / eval200)."""

from __future__ import annotations

import json

from evi_harness.config import load_config
from evi_harness.data import create_frozen_splits, load_browsecomp_examples


def main() -> None:
    cfg = load_config()
    examples = load_browsecomp_examples(cfg.decrypted_dataset)
    splits = create_frozen_splits(
        examples=examples,
        splits_dir=cfg.splits_dir,
        seed=cfg.random_seed,
        smoke_n=10,
        dev_n=100,
        eval_n=200,
    )
    summary = {}
    for name in splits:
        manifest = json.loads((cfg.splits_dir / f"{name}.json").read_text(encoding="utf-8"))
        summary[name] = {
            "count": manifest["count"],
            "bucket_distribution": manifest["bucket_distribution"],
        }
    print(json.dumps({"total_dataset": len(examples), "splits": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
