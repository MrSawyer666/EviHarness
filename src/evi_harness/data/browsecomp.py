from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Set

from evi_harness.schemas import BenchmarkExample


_PASSAGE_ID_RE = re.compile(r"^browsecomp_plus_(\d+)_(\d+)$")


def normalize_doc_id(raw_id: str) -> str:
    """Map passage IDs like 'browsecomp_plus_86190_1' to parent doc_id '86190'."""
    text = str(raw_id).strip()
    m = _PASSAGE_ID_RE.match(text)
    if m:
        return m.group(1)
    return text


def load_qrels(qrel_path: str | Path) -> Dict[str, Set[str]]:
    qrels: Dict[str, Set[str]] = defaultdict(set)
    with Path(qrel_path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                qrels[str(parts[0])].add(normalize_doc_id(parts[2]))
    return dict(qrels)


def load_browsecomp_examples(
    dataset_path: str | Path,
    allowed_query_ids: Optional[Set[str]] = None,
    limit: Optional[int] = None,
) -> List[BenchmarkExample]:
    examples: List[BenchmarkExample] = []
    with Path(dataset_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["query_id"])
            if allowed_query_ids is not None and qid not in allowed_query_ids:
                continue
            evidence_ids = [
                normalize_doc_id(d["docid"]) for d in row.get("evidence_docs", [])
            ]
            gold_ids = [
                normalize_doc_id(d["docid"]) for d in row.get("gold_docs", [])
            ]
            examples.append(
                BenchmarkExample(
                    query_id=qid,
                    query=row["query"],
                    answer=row.get("answer", ""),
                    evidence_docids=evidence_ids,
                    gold_docids=gold_ids,
                    metadata={
                        "num_evidence_docs": len(evidence_ids),
                        "num_gold_docs": len(gold_ids),
                        "num_negative_docs": len(row.get("negative_docs", [])),
                    },
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    return examples


def _difficulty_bucket(example: BenchmarkExample) -> str:
    n_ev = len(example.evidence_docids)
    if n_ev <= 3:
        return "low_ev_1_3"
    if n_ev <= 6:
        return "mid_ev_4_6"
    return "high_ev_7plus"


def create_frozen_splits(
    examples: Sequence[BenchmarkExample],
    splits_dir: str | Path,
    seed: int = 20260715,
    smoke_n: int = 10,
    dev_n: int = 100,
    eval_n: int = 200,
) -> Dict[str, List[str]]:
    """Create deterministic, non-overlapping, evidence-count-stratified splits.

    - smoke10 is a deterministic subset of dev100 (for fast sanity checks).
    - dev100 and eval200 are strictly disjoint (zero leakage).
    """
    if dev_n + eval_n > len(examples):
        raise ValueError(
            f"Requested dev_n={dev_n} + eval_n={eval_n} exceeds dataset size {len(examples)}"
        )

    rng = random.Random(seed)
    by_bucket: Dict[str, List[BenchmarkExample]] = defaultdict(list)
    for ex in sorted(examples, key=lambda x: int(x.query_id) if x.query_id.isdigit() else x.query_id):
        by_bucket[_difficulty_bucket(ex)].append(ex)

    # Shuffle inside each bucket deterministically, then interleave round-robin
    interleaved: List[BenchmarkExample] = []
    bucket_names = sorted(by_bucket.keys())
    for b in bucket_names:
        rng.shuffle(by_bucket[b])

    max_len = max(len(by_bucket[b]) for b in bucket_names)
    for i in range(max_len):
        for b in bucket_names:
            if i < len(by_bucket[b]):
                interleaved.append(by_bucket[b][i])

    dev_examples = interleaved[:dev_n]
    eval_examples = interleaved[dev_n : dev_n + eval_n]
    smoke_examples = dev_examples[:smoke_n]

    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "smoke10": [ex.query_id for ex in smoke_examples],
        "dev100": [ex.query_id for ex in dev_examples],
        "eval200": [ex.query_id for ex in eval_examples],
    }

    for split_name, qids in splits.items():
        id_set = set(qids)
        subset = [ex for ex in examples if ex.query_id in id_set]
        bucket_counts: Dict[str, int] = defaultdict(int)
        for ex in subset:
            bucket_counts[_difficulty_bucket(ex)] += 1

        manifest = {
            "split_name": split_name,
            "seed": seed,
            "count": len(qids),
            "bucket_distribution": dict(sorted(bucket_counts.items())),
            "query_ids": qids,
        }
        (out_dir / f"{split_name}.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return splits


def load_split_query_ids(splits_dir: str | Path, split_name: str) -> List[str]:
    manifest_path = Path(splits_dir) / f"{split_name}.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [str(q) for q in data["query_ids"]]
