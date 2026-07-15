from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BenchmarkExample:
    query_id: str
    query: str
    answer: str
    evidence_docids: List[str] = field(default_factory=list)
    gold_docids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Passage:
    passage_id: str
    doc_id: str
    text: str
    score: float
    rank: int = 0
    source_query: str = ""
    extracted_years: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Passage":
        return cls(**data)


@dataclass
class WorkspaceOpRecord:
    op_name: str
    params: Dict[str, Any]
    input_count: int
    output_count: int
    dropped_count: int = 0
    drop_rate: float = 0.0
    warning: Optional[str] = None
    recovered_top_dropped_ids: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class ControlDecision:
    action: str  # "stop" | "continue" | "escalate_s2" | "redirect"
    reason: str
    s1_confidence: Optional[float] = None
    novelty_ratio: Optional[float] = None
    subgoal_coverage: Optional[float] = None
    escalated_to_s2: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_usd: float = 0.0


@dataclass
class LatencyBreakdown:
    retrieval_ms: float = 0.0
    workspace_ms: float = 0.0
    s1_gate_ms: float = 0.0
    s2_llm_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.workspace_ms + self.s1_gate_ms + self.s2_llm_ms

    def add(self, other: "LatencyBreakdown") -> None:
        self.retrieval_ms += other.retrieval_ms
        self.workspace_ms += other.workspace_ms
        self.s1_gate_ms += other.s1_gate_ms
        self.s2_llm_ms += other.s2_llm_ms


@dataclass
class TurnTrace:
    turn_idx: int
    query_issued: str
    cache_hit: bool
    retrieved_passage_ids: List[str] = field(default_factory=list)
    retrieved_doc_ids: List[str] = field(default_factory=list)
    delivered_passage_ids: List[str] = field(default_factory=list)
    workspace_ops: List[WorkspaceOpRecord] = field(default_factory=list)
    dsl_code: Optional[str] = None
    dsl_line_traces: List[Dict[str, Any]] = field(default_factory=list)
    decision: Optional[ControlDecision] = None
    latency: LatencyBreakdown = field(default_factory=LatencyBreakdown)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_usd: float = 0.0


@dataclass
class RunTrace:
    run_id: str
    query_id: str
    query: str
    tier: str
    policy_name: str
    cutoff_year: Optional[int] = None
    status: str = "completed"
    final_answer: str = ""
    citations: List[str] = field(default_factory=list)
    turns: List[TurnTrace] = field(default_factory=list)
    tool_call_counts: Dict[str, int] = field(default_factory=dict)
    retrieved_docids: List[str] = field(default_factory=list)
    delivered_docids: List[str] = field(default_factory=list)
    total_latency: LatencyBreakdown = field(default_factory=LatencyBreakdown)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_estimated_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
