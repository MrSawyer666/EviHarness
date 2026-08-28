from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evi_harness.data.browsecomp import normalize_doc_id
from evi_harness.schemas import BenchmarkExample, RunTrace


_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are",
    "has", "have", "had", "not", "but", "they", "their", "them", "been", "being",
    "into", "over", "under", "about", "after", "before", "between", "during",
    "which", "where", "when", "what", "who", "whom", "whose", "there", "here",
    "also", "more", "most", "some", "such", "than", "then", "very", "only",
    "both", "each", "other", "could", "would", "should", "based", "answer",
    "final", "according", "passages", "evidence", "document", "mentioned",
}
_TOKEN_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")
_PROPER_OR_NUM_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9\-]{2,}|\d{2,4})\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;。！？])\s+|\n+")


@dataclass
class EvidenceGraphNode:
    node_id: str
    node_type: str  # "question" | "query" | "doc" | "claim" | "answer"
    label: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceGraphEdge:
    source: str
    target: str
    edge_type: str
    # "issues_query" | "retrieves_doc" | "delivers_doc" | "cites_doc"
    # | "supports_claim" | "composes_answer" | "supports_answer"


@dataclass
class ClaimAuditItem:
    claim_id: str
    claim_text: str
    supported: bool
    grounding_score: float
    supporting_doc_ids: List[str] = field(default_factory=list)
    matched_tokens: List[str] = field(default_factory=list)
    missing_tokens: List[str] = field(default_factory=list)
    citation_aligned: bool = False
    status: str = "unverified_no_text"
    # "supported_cited" | "supported_uncited" | "unsupported_parametric" | "unverified_no_text"


@dataclass
class TrajectoryAuditRecord:
    query_id: str
    is_correct: Optional[bool]
    failure_category: str
    # One of:
    # - success_grounded
    # - lucky_ungrounded_parametric (correct answer without any ground-truth evidence delivered!)
    # - retrieval_miss (ground-truth evidence never appeared in retrieved_docids)
    # - delivery_truncation (evidence retrieved in pool, but never delivered to LLM context)
    # - premature_stop (stopped before max_turns while missing required evidence)
    # - synthesis_or_reasoning_error (evidence delivered, yet final answer wrong)
    evidence_retrieved_count: int
    evidence_delivered_count: int
    evidence_total_count: int
    filter_drop_warnings: int
    turns_used: int
    nodes: List[EvidenceGraphNode] = field(default_factory=list)
    edges: List[EvidenceGraphEdge] = field(default_factory=list)
    claims: List[ClaimAuditItem] = field(default_factory=list)
    claim_support_rate: Optional[float] = None
    unsupported_claim_count: int = 0
    citation_alignment_rate: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def decompose_claims(final_answer: str) -> List[str]:
    """Decompose a final answer into concise atomic claims while keeping short entity answers intact."""
    cleaned = final_answer.strip()
    if not cleaned:
        return []
    # Strip inline citation tags like [doc=123] or [1] for clean text verification
    cleaned_no_cit = re.sub(r"\[(?:doc=)?[\w\-,\s]+\]", "", cleaned).strip()
    if not cleaned_no_cit:
        cleaned_no_cit = cleaned

    raw_parts = _SENT_SPLIT_RE.split(cleaned_no_cit)
    claims: List[str] = []
    for part in raw_parts:
        s = re.sub(r"^[\-\*\d\.\)\s]+", "", part).strip()
        if not s:
            continue
        # Preserve even short entity answers (e.g., '"heroes"', "1994", "Paris")
        if len(s) >= 2:
            claims.append(s)
    return claims[:12]


def _extract_salient_terms(text: str) -> Tuple[List[str], List[str]]:
    """Return (content_tokens, high_salience_entities_or_numbers)."""
    raw_toks = _TOKEN_RE.findall(text.lower())
    content = list(dict.fromkeys(t for t in raw_toks if (len(t) >= 3 or t.isdigit()) and t not in _STOPWORDS))
    if not content and raw_toks:
        content = list(dict.fromkeys(raw_toks))
    entities = list(
        dict.fromkeys(
            m.group(0).lower()
            for m in _PROPER_OR_NUM_RE.finditer(text)
            if m.group(0).lower() not in _STOPWORDS
        )
    )
    return content, entities


def audit_claims_against_passages(
    final_answer: str,
    delivered_doc_texts: Dict[str, str],
    citations: Sequence[str] = (),
    *,
    support_threshold: float = 0.50,
) -> List[ClaimAuditItem]:
    """Verify every atomic claim in `final_answer` against delivered document texts.

    Flags claims not substantiated by delivered context (`unsupported_parametric`),
    as well as claims supported by delivered docs that the LLM forgot to cite (`supported_uncited`).
    """
    claims = decompose_claims(final_answer)
    if not claims:
        return []

    cited_set = {normalize_doc_id(c) for c in citations}
    norm_docs: Dict[str, str] = {}
    for did, txt in delivered_doc_texts.items():
        nd = normalize_doc_id(did)
        if txt:
            norm_docs[nd] = (norm_docs.get(nd, "") + "\n" + txt).lower()

    if not norm_docs:
        return [
            ClaimAuditItem(
                claim_id=f"C{idx}",
                claim_text=c,
                supported=False,
                grounding_score=0.0,
                status="unverified_no_text",
            )
            for idx, c in enumerate(claims, start=1)
        ]

    combined_corpus = "\n".join(norm_docs.values())
    results: List[ClaimAuditItem] = []

    for idx, claim in enumerate(claims, start=1):
        content_toks, entity_toks = _extract_salient_terms(claim)
        claim_norm = re.sub(r"[\"'`“”‘’]+", "", claim).strip().lower()

        doc_scores: List[Tuple[float, str]] = []
        for did, doc_low in norm_docs.items():
            tok_hits = sum(1 for t in content_toks if t in doc_low)
            tok_rec = tok_hits / max(1, len(content_toks))
            if entity_toks:
                ent_hits = sum(1 for e in entity_toks if e in doc_low)
                ent_rec = ent_hits / len(entity_toks)
                sc = 0.55 * tok_rec + 0.45 * ent_rec
            else:
                sc = tok_rec
            if 3 <= len(claim_norm) <= 80 and claim_norm in doc_low:
                sc = max(sc, 0.95)
            if sc > 0.0:
                doc_scores.append((sc, did))

        doc_scores.sort(key=lambda x: x[0], reverse=True)

        # Cross-document union support for multi-hop synthesis sentences
        matched = [t for t in content_toks if t in combined_corpus]
        missing = [t for t in content_toks if t not in combined_corpus]
        union_tok_rec = len(matched) / max(1, len(content_toks))
        if entity_toks:
            union_ent_rec = sum(1 for e in entity_toks if e in combined_corpus) / len(entity_toks)
            union_score = 0.55 * union_tok_rec + 0.45 * union_ent_rec
        else:
            union_score = union_tok_rec

        best_single = doc_scores[0][0] if doc_scores else 0.0
        grounding_score = round(min(1.0, max(best_single, union_score)), 4)
        supported = grounding_score >= support_threshold

        # Supporting docs: up to top 3 docs contributing >= 0.35 (or top 1 if supported)
        supp_docs = [did for sc, did in doc_scores if sc >= max(0.35, support_threshold * 0.7)][:3]
        if supported and not supp_docs and doc_scores:
            supp_docs = [doc_scores[0][1]]

        citation_aligned = bool(cited_set & set(supp_docs)) if supp_docs else False
        if supported:
            status = "supported_cited" if citation_aligned else "supported_uncited"
        else:
            status = "unsupported_parametric"

        results.append(
            ClaimAuditItem(
                claim_id=f"C{idx}",
                claim_text=claim,
                supported=supported,
                grounding_score=grounding_score,
                supporting_doc_ids=supp_docs,
                matched_tokens=matched[:12],
                missing_tokens=missing[:12],
                citation_aligned=citation_aligned,
                status=status,
            )
        )
    return results


def build_evidential_graph_and_audit(
    trace: RunTrace,
    example: BenchmarkExample,
    *,
    is_correct: Optional[bool] = None,
    max_turns_allowed: int = 6,
    delivered_doc_texts: Optional[Dict[str, str]] = None,
) -> TrajectoryAuditRecord:
    """SearchAtlas-inspired Evidential Query Graph builder + 4-way failure classifier + Claim-level grounding.

    Links question -> per-turn queries -> retrieved/delivered docs -> atomic claims -> cited final answer,
    then diagnoses exact failure mode across retrieval, workspace delivery, early stopping,
    reasoning/synthesis, and ungrounded parametric leakage.
    """
    ev_set: Set[str] = set(example.evidence_docids)
    gold_set: Set[str] = set(example.gold_docids)
    ret_set: Set[str] = set(trace.retrieved_docids)
    del_set: Set[str] = set(trace.delivered_docids)

    ev_retrieved = ev_set & ret_set
    ev_delivered = ev_set & del_set

    nodes: List[EvidenceGraphNode] = [
        EvidenceGraphNode("Q", "question", example.query[:160])
    ]
    edges: List[EvidenceGraphEdge] = []
    added_docs: Set[str] = set()
    drop_warnings = 0

    for t in trace.turns:
        q_node_id = f"T{t.turn_idx}"
        nodes.append(
            EvidenceGraphNode(
                q_node_id,
                "query",
                t.query_issued or "[answer]",
                metadata={
                    "turn_idx": t.turn_idx,
                    "cache_hit": t.cache_hit,
                    "has_dsl": bool(t.dsl_code),
                    "s1_confidence": t.decision.s1_confidence if t.decision else None,
                    "decision_action": t.decision.action if t.decision else None,
                },
            )
        )
        edges.append(EvidenceGraphEdge("Q", q_node_id, "issues_query"))

        for op in t.workspace_ops:
            if op.warning:
                drop_warnings += 1

        delivered_doc_in_turn = {normalize_doc_id(pid) for pid in t.delivered_passage_ids}
        for doc_id in t.retrieved_doc_ids:
            nd = normalize_doc_id(doc_id)
            d_node = f"D_{nd}"
            if d_node not in added_docs:
                nodes.append(
                    EvidenceGraphNode(
                        d_node,
                        "doc",
                        nd,
                        metadata={
                            "is_ground_truth_evidence": nd in ev_set,
                            "is_gold_evidence": nd in gold_set,
                            "delivered": nd in del_set,
                        },
                    )
                )
                added_docs.add(d_node)
            edges.append(EvidenceGraphEdge(q_node_id, d_node, "retrieves_doc"))
            if nd in delivered_doc_in_turn:
                edges.append(EvidenceGraphEdge(q_node_id, d_node, "delivers_doc"))

    # Claim-level grounding audit (when delivered passage texts are available)
    claims: List[ClaimAuditItem] = []
    claim_support_rate: Optional[float] = None
    unsupported_cnt = 0
    citation_align_rate: Optional[float] = None

    if delivered_doc_texts is not None:
        claims = audit_claims_against_passages(
            trace.final_answer, delivered_doc_texts, trace.citations
        )
        if claims:
            supp_cnt = sum(1 for c in claims if c.supported)
            unsupported_cnt = len(claims) - supp_cnt
            claim_support_rate = round(supp_cnt / len(claims), 4)
            citation_align_rate = round(
                sum(1 for c in claims if c.citation_aligned) / len(claims), 4
            )
            for c in claims:
                nodes.append(
                    EvidenceGraphNode(
                        c.claim_id,
                        "claim",
                        c.claim_text[:120],
                        metadata={
                            "supported": c.supported,
                            "grounding_score": c.grounding_score,
                            "status": c.status,
                            "supporting_doc_ids": c.supporting_doc_ids,
                        },
                    )
                )
                for sdoc in c.supporting_doc_ids:
                    d_node = f"D_{normalize_doc_id(sdoc)}"
                    if d_node in added_docs:
                        edges.append(EvidenceGraphEdge(d_node, c.claim_id, "supports_claim"))
                edges.append(EvidenceGraphEdge(c.claim_id, "A", "composes_answer"))

    nodes.append(EvidenceGraphNode("A", "answer", trace.final_answer[:160]))
    for cid in trace.citations:
        d_node = f"D_{normalize_doc_id(cid)}"
        if d_node in added_docs:
            edges.append(EvidenceGraphEdge(d_node, "A", "cites_doc"))

    # Classify trajectory outcome into interpretable root cause
    turns_used = len(trace.turns)
    stopped_early = turns_used < max_turns_allowed

    if is_correct is True:
        category = "success_grounded" if len(ev_delivered) > 0 else "lucky_ungrounded_parametric"
    elif is_correct is False:
        if len(ev_retrieved) == 0:
            category = "premature_stop" if stopped_early else "retrieval_miss"
        elif len(ev_delivered) == 0:
            category = "delivery_truncation"
        elif stopped_early and len(ev_delivered) < len(ev_set):
            category = "premature_stop"
        else:
            category = "synthesis_or_reasoning_error"
    else:
        if len(ev_retrieved) == 0:
            category = "retrieval_miss"
        elif len(ev_delivered) == 0:
            category = "delivery_truncation"
        else:
            category = "evidence_delivered_unjudged"

    return TrajectoryAuditRecord(
        query_id=trace.query_id,
        is_correct=is_correct,
        failure_category=category,
        evidence_retrieved_count=len(ev_retrieved),
        evidence_delivered_count=len(ev_delivered),
        evidence_total_count=len(ev_set),
        filter_drop_warnings=drop_warnings,
        turns_used=turns_used,
        nodes=nodes,
        edges=edges,
        claims=claims,
        claim_support_rate=claim_support_rate,
        unsupported_claim_count=unsupported_cnt,
        citation_alignment_rate=citation_align_rate,
    )


def summarize_audit_records(records: Sequence[TrajectoryAuditRecord]) -> Dict[str, Any]:
    counts = Counter(r.failure_category for r in records)
    n = len(records)
    out: Dict[str, Any] = {
        "total_audited": n,
        "category_counts": dict(counts),
        "category_ratios": {k: round(v / n, 4) for k, v in counts.items()} if n else {},
        "total_filter_drop_warnings": sum(r.filter_drop_warnings for r in records),
    }
    claim_recs = [r for r in records if r.claim_support_rate is not None]
    if claim_recs:
        total_claims = sum(len(r.claims) for r in claim_recs)
        total_unsupp = sum(r.unsupported_claim_count for r in claim_recs)
        out["claim_grounding_summary"] = {
            "queries_with_claims": len(claim_recs),
            "total_claims_audited": total_claims,
            "total_unsupported_claims": total_unsupp,
            "claim_support_rate_micro": round((total_claims - total_unsupp) / max(1, total_claims), 4),
            "mean_claim_support_rate": round(
                sum(float(r.claim_support_rate or 0.0) for r in claim_recs) / len(claim_recs), 4
            ),
            "mean_citation_alignment_rate": round(
                sum(float(r.citation_alignment_rate or 0.0) for r in claim_recs) / len(claim_recs), 4
            ),
        }
    return out
