from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from evi_harness.schemas import RunTrace


def to_browsecomp_record(trace: RunTrace) -> Dict[str, Any]:
    """Convert internal RunTrace into official texttron/BrowseComp-Plus JSON format.

    Compatible directly with `scripts_evaluation/evaluate_run.py`.
    """
    return {
        "query_id": str(trace.query_id),
        "tool_call_counts": dict(trace.tool_call_counts),
        "status": trace.status,
        "retrieved_docids": list(dict.fromkeys(trace.retrieved_docids)),
        "result": [
            {
                "type": "output_text",
                "output": trace.final_answer,
            }
        ],
    }


def export_browsecomp_run(
    traces: Iterable[RunTrace],
    output_dir: str | Path,
) -> List[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for trace in traces:
        record = to_browsecomp_record(trace)
        file_path = out / f"{trace.query_id}.json"
        file_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(file_path)
    return written
