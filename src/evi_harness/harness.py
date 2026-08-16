from __future__ import annotations

from dataclasses import asdict
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from evi_harness.config import BudgetTierConfig
from evi_harness.control.policy import (
    BaseStopController,
    CalibratedBudgetRouter,
    HeuristicStagnationController,
    System1Scorer,
)
from evi_harness.llm.client import BaseLLMClient, LLMResponse
from evi_harness.retrieval.base import BaseRetriever
from evi_harness.schemas import (
    BenchmarkExample,
    ControlDecision,
    LatencyBreakdown,
    Passage,
    RunTrace,
    TurnTrace,
)
from evi_harness.telemetry import StageTimer
from evi_harness.workspace.dsl import WorkspaceDSLExecutor
from evi_harness.workspace.pool import CandidateWorkspace, SubgoalSpec


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_agent_json(text: str) -> Dict[str, Any]:
    """Robustly parse JSON action payload from LLM output with safe fallback."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    m = _JSON_BLOCK_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {"action": "answer", "answer": cleaned, "citations": []}


def _format_passages_for_prompt(passages: Sequence[Passage], max_chars: int = 750) -> str:
    if not passages:
        return "(no passages delivered yet)"
    blocks: List[str] = []
    for p in passages:
        snippet = p.text[:max_chars].replace("\n", " ").strip()
        blocks.append(f"[{p.passage_id} | doc={p.doc_id} | score={p.score:.2f}] {snippet}")
    return "\n".join(blocks)


B1_SYSTEM_PROMPT = """You are a precise multi-hop research agent.
At each step you must output ONLY a valid JSON object (no markdown prose outside JSON).
Choose one action:
1. Search for missing facts:
   {"action": "search", "query": "<concise keyword search query>"}
2. Give final answer when you have enough evidence:
   {"action": "answer", "answer": "<concise exact answer>", "citations": ["<doc_id>", ...]}
Do not repeat identical queries. Always ground answers in retrieved passages."""


PSA_SYSTEM_PROMPT = """You are a Programmatic Search Agent over a persistent Top-50 candidate passage workspace.
Output ONLY a compact valid JSON object (no prose outside JSON).
Rules:
- As soon as you can confidently identify the exact answer from the delivered passages, IMMEDIATELY choose action="answer". Do NOT waste turns looping workspace_only.
- Never repeat an identical search query or identical workspace_ops.
- Only include "subgoals" on Turn 1 (2-4 concise subgoals, 1-2 keywords each).
- Use "inspect_doc_id" if a specific doc already in the pool needs full-text inspection (up to 2400 chars).

Actions:
1. Search & refine workspace:
   {"action": "search", "query": "<concise keyword query>", "subgoals": [...Turn 1 only...], "workspace_ops": {"must_include_any": [], "rerank_query": "<short focused phrase>", "focus_terms": [], "inspect_doc_id": ""}}
2. Re-query existing pool without new search:
   {"action": "workspace_only", "workspace_ops": {"must_include_any": [], "rerank_query": "<short focused phrase>", "focus_terms": [], "inspect_doc_id": ""}}
3. Final grounded answer:
   {"action": "answer", "answer": "<concise exact answer>", "citations": ["<doc_id>", ...]}"""


PSA_DSL_SYSTEM_PROMPT = """You are a Programmatic Search Agent (PSA) writing concise, composable search programs over a persistent Top-50 candidate passage workspace.
Output ONLY a compact valid JSON object (no prose outside JSON).

Available DSL variables (persist across turns):
- `pool`: all passages retrieved so far across turns
- `unseen`: passages in `pool` not yet delivered to you
- any variable you assigned in earlier turns (e.g. `a`, `b`, `h1`)

Available DSL functions (max 10 lines, max 2 retrieve() calls per turn, NO loops/imports/methods):
- `retrieve(query, k=50)` -> fetch & ingest Top-k passages into `pool`
- `filter(cands, any=[...], all=[...], exclude=[...], max_year=None)` -> filter with drop-guard
- `dedupe(cands, sim=0.80, max_per_doc=2)` -> remove near-duplicates
- `rerank(cands, query, k=16)` -> semantic rerank against a focused subgoal query
- `unseen_only(cands)` -> exclude previously shown passages
- `union(a, b)` or `a | b` -> merge candidate sets
- `intersect(a, b)` or `a & b` -> doc-bridged multi-hop intersection of two constraint branches
- `group_by_doc(cands, max_per_doc=1)` -> diverse parent documents
- `inspect(doc_id, max_chars=2200)` -> expand full text of a promising doc already in `pool`
- `extract(cands, focus=[...], max_chars=900)` -> compact anchor-focused snippets
- `deliver(cands, k=8)` -> present final passages (auto-reserves unseen slots)

Rules:
- As soon as the exact target answer can be confidently identified, IMMEDIATELY emit `{"action": "answer", "answer": "...", "citations": ["<doc_id>"]}`.
- Prefer 1 targeted `retrieve()` per turn (use 2 `retrieve()` calls ONLY on Turn 1 when splitting distinct constraints); exploit `filter`, `rerank`, `unseen`, and `inspect(doc_id)` on `pool` instead of redundant searches.
- Only include `"subgoals"` on Turn 1 (2-4 short subgoals, 1-2 keywords each).
- Never repeat identical retrieve queries or identical programs.

Actions:
1. Execute a composable search program:
   {"action": "program", "subgoals": [...Turn 1 only...], "code": "h1 = retrieve('...')\nc = dedupe(pool)\ntop = rerank(c, '...')\ndeliver(extract(top, focus=['...']), k=8)"}
2. Emit final grounded answer:
   {"action": "answer", "answer": "<concise exact answer>", "citations": ["<doc_id>", ...]}"""


SYNTHESIS_SYSTEM_PROMPT = """You are synthesizing the final grounded answer from collected evidence passages.
Return ONLY valid JSON:
{"answer": "<concise exact answer>", "citations": ["<doc_id>", ...]}
Rely strictly on the provided passages and cite their doc IDs."""


class SearchHarness:
    """Unified, framework-free Search Agent Harness supporting 6 comparable modes:

    - b1_query_only: Fixed Top-5 retrieval + standard ReAct query loop (Strong Baseline B1).
    - b2_heuristic_stop: B1 + RAAC-inspired programmatic novelty stagnation control (Strong Baseline B2).
    - psa_workspace: Flat-JSON Top-50 CandidateWorkspace (Phase 2A ablation baseline).
    - evi_harness_full: Flat-JSON Workspace + Calibrated S1/S2 Router (Phase 3A baseline).
    - psa_dsl: True AST-sandboxed Programmatic Search DSL over persistent CandidateWorkspace.
    - evi_harness_dsl: Full flagship system (AST-sandboxed PSA DSL + Calibrated S1/S2 Router).
    """

    VALID_MODES = (
        "b1_query_only",
        "b2_heuristic_stop",
        "psa_workspace",
        "evi_harness_full",
        "psa_dsl",
        "evi_harness_dsl",
    )

    def __init__(
        self,
        *,
        retriever: BaseRetriever,
        llm: BaseLLMClient,
        mode: str = "evi_harness_full",
        rerank_scorer: Optional[Callable[[str, Passage], float]] = None,
        batch_rerank_scorer: Optional[Callable[[str, Sequence[Passage]], Sequence[float]]] = None,
        s1_scorer: Optional[System1Scorer] = None,
        controller: Optional[BaseStopController] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}. Valid: {self.VALID_MODES}")
        self.retriever = retriever
        self.llm = llm
        self.mode = mode
        self.rerank_scorer = rerank_scorer
        self.batch_rerank_scorer = batch_rerank_scorer
        self.s1_scorer = s1_scorer
        self.controller = controller

    def _build_controller(self) -> Optional[BaseStopController]:
        if self.controller is not None:
            return self.controller
        if self.mode == "b2_heuristic_stop":
            return HeuristicStagnationController(min_novelty=0.20, stagnation_patience=2)
        if self.mode in ("evi_harness_full", "evi_harness_dsl"):
            if self.s1_scorer is None:
                raise ValueError(f"mode={self.mode!r} requires an s1_scorer or explicit controller.")
            return CalibratedBudgetRouter(self.s1_scorer)
        return None

    def _uses_workspace(self) -> bool:
        return self.mode in ("psa_workspace", "evi_harness_full", "psa_dsl", "evi_harness_dsl")

    def _uses_dsl(self) -> bool:
        return self.mode in ("psa_dsl", "evi_harness_dsl")

    def run_example(
        self,
        example: BenchmarkExample,
        *,
        run_id: str,
        tier: BudgetTierConfig,
        cutoff_year: Optional[int] = None,
    ) -> RunTrace:
        controller = self._build_controller()
        if hasattr(controller, "reset"):
            controller.reset()  # type: ignore[union-attr]

        workspace = CandidateWorkspace(cutoff_year=cutoff_year)
        use_ws = self._uses_workspace()
        use_dsl = self._uses_dsl()
        sys_prompt = PSA_DSL_SYSTEM_PROMPT if use_dsl else (PSA_SYSTEM_PROMPT if use_ws else B1_SYSTEM_PROMPT)

        dsl_executor = (
            WorkspaceDSLExecutor(
                workspace=workspace,
                retriever=self.retriever,
                rerank_scorer=self.rerank_scorer,
                batch_rerank_scorer=self.batch_rerank_scorer,
                default_retrieve_k=tier.retrieve_k,
                default_context_k=tier.context_k,
            )
            if use_dsl
            else None
        )

        trace = RunTrace(
            run_id=run_id,
            query_id=example.query_id,
            query=example.query,
            tier=tier.name,
            policy_name=self.mode,
            cutoff_year=cutoff_year,
            tool_call_counts={"search": 0, "workspace_only": 0, "dsl_program": 0, "s1_gate": 0, "s2_llm": 0},
        )

        delivered_history: List[Passage] = []
        ever_delivered_pids: set[str] = set()
        retrieved_doc_set: List[str] = []
        delivered_doc_set: List[str] = []
        seen_queries: List[str] = []
        last_ws_sig: Optional[str] = None
        last_guard_warnings: List[str] = []

        for turn_idx in range(1, tier.max_turns + 1):
            # Allow 2 parallel retrieve() branches on Turn 1 for multi-constraint coverage,
            # and enforce 1 focused retrieve() on Turns 2+ to keep total search budget tight.
            if dsl_executor is not None:
                dsl_executor.max_retrievals_per_program = 2 if turn_idx == 1 else 1
            turn_lat = LatencyBreakdown()
            user_prompt = self._build_turn_prompt(
                question=example.query,
                turn_idx=turn_idx,
                max_turns=tier.max_turns,
                seen_queries=seen_queries,
                delivered=delivered_history[: tier.context_k * 2],
                workspace=workspace if use_ws else None,
                warnings=last_guard_warnings,
                dsl_vars=dsl_executor.variable_summary if dsl_executor is not None else None,
            )
            last_guard_warnings = []

            s2_resp = self.llm.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=500,
                json_mode=True,
            )
            trace.tool_call_counts["s2_llm"] += 1
            turn_lat.s2_llm_ms += s2_resp.latency_ms
            action_obj = parse_agent_json(s2_resp.content)
            action = str(action_obj.get("action", "answer")).lower().strip()

            # Register structured subgoals if proposed by PSA agent
            if use_ws and not workspace.subgoals and isinstance(action_obj.get("subgoals"), list):
                parsed_sgs: List[SubgoalSpec] = []
                for idx, item in enumerate(action_obj["subgoals"][:6], start=1):
                    if isinstance(item, dict):
                        kws = [str(k) for k in item.get("keywords", []) if str(k).strip()]
                        parsed_sgs.append(
                            SubgoalSpec(
                                subgoal_id=str(item.get("id", f"sg{idx}")),
                                description=str(item.get("description", "")),
                                required_keywords=kws,
                            )
                        )
                workspace.set_subgoals(parsed_sgs)

            if action == "answer":
                trace.final_answer = str(action_obj.get("answer", "")).strip()
                trace.citations = [str(c) for c in action_obj.get("citations", [])]
                t_trace = TurnTrace(
                    turn_idx=turn_idx,
                    query_issued="",
                    cache_hit=False,
                    decision=ControlDecision(action="stop", reason="Agent emitted final answer."),
                    latency=turn_lat,
                    prompt_tokens=s2_resp.prompt_tokens,
                    completion_tokens=s2_resp.completion_tokens,
                    estimated_usd=s2_resp.estimated_usd,
                )
                self._accumulate_turn(trace, t_trace)
                break

            # Execute search / workspace / AST-sandboxed DSL program
            turn_ops = []
            cache_hit = False
            query_issued = ""
            retrieved_passages: List[Passage] = []
            novelty_ratio = 0.0
            dsl_code_str: Optional[str] = None
            dsl_line_traces: List[Dict[str, Any]] = []

            if use_dsl and dsl_executor is not None:
                dsl_code_str = str(action_obj.get("code") or "").strip()
                if not dsl_code_str:
                    # Graceful fallback if model emitted action='search' with 'query' instead of 'code'
                    q_fb = str(action_obj.get("query") or example.query).replace("'", "")
                    dsl_code_str = f"h = retrieve('{q_fb}')\nc = dedupe(pool)\ntop = rerank(c, '{q_fb}')\ndeliver(top, k={tier.context_k})"
                if dsl_code_str == last_ws_sig:
                    last_guard_warnings.append(
                        "Duplicate DSL program repeated; write a new query/filter/inspect or emit final answer."
                    )
                last_ws_sig = dsl_code_str

                dsl_res = dsl_executor.execute(dsl_code_str)
                trace.tool_call_counts["dsl_program"] += 1
                trace.tool_call_counts["search"] += len(dsl_res.queries_issued)
                if not dsl_res.queries_issued:
                    trace.tool_call_counts["workspace_only"] += 1

                turn_lat.retrieval_ms += dsl_res.retrieval_ms
                turn_lat.workspace_ms += dsl_res.workspace_ms
                cache_hit = dsl_res.cache_hits > 0 and dsl_res.cache_hits == len(dsl_res.queries_issued)
                query_issued = " | ".join(dsl_res.queries_issued) if dsl_res.queries_issued else "[dsl_workspace_only]"
                for q_i in dsl_res.queries_issued:
                    if q_i.lower() in {q.lower() for q in seen_queries}:
                        last_guard_warnings.append(f"Duplicate retrieve query ({q_i!r}); diversify keywords.")
                    seen_queries.append(q_i)

                retrieved_passages = dsl_res.retrieved_passages
                for p in retrieved_passages:
                    if p.doc_id not in retrieved_doc_set:
                        retrieved_doc_set.append(p.doc_id)

                turn_ops = dsl_res.ops
                dsl_line_traces = [asdict(lt) for lt in dsl_res.line_traces]
                novelty_ratio = dsl_res.novelty_ratio
                last_guard_warnings.extend(dsl_res.warnings)

                if dsl_res.ok:
                    delivered = dsl_res.delivered
                else:
                    last_guard_warnings.append(f"DSL execution error: {dsl_res.error}. Fix syntax/args next turn.")
                    delivered = [p for p in workspace.all_passages if p.passage_id not in ever_delivered_pids][: tier.context_k]
            elif action == "workspace_only" and use_ws and workspace.size > 0:
                trace.tool_call_counts["workspace_only"] += 1
                query_issued = "[workspace_only]"
                ws_sig = json.dumps(action_obj.get("workspace_ops") or {}, sort_keys=True)
                if ws_sig == last_ws_sig:
                    last_guard_warnings.append(
                        "Duplicate workspace_only operation detected; either issue a NEW search query, inspect a specific doc_id, or emit final answer."
                    )
                last_ws_sig = ws_sig
            else:
                query_issued = str(action_obj.get("query") or example.query).strip()
                if query_issued.lower() in {q.lower() for q in seen_queries}:
                    last_guard_warnings.append(
                        f"Duplicate query repeated ({query_issued!r}); use substantially different keywords next turn or emit final answer."
                    )
                seen_queries.append(query_issued)
                last_ws_sig = None
                top_k = tier.retrieve_k if use_ws else tier.context_k
                ret_res = self.retriever.search(query_issued, top_k=top_k)
                trace.tool_call_counts["search"] += 1
                turn_lat.retrieval_ms += ret_res.latency_ms
                cache_hit = ret_res.cache_hit
                retrieved_passages = ret_res.passages
                for p in retrieved_passages:
                    if p.doc_id not in retrieved_doc_set:
                        retrieved_doc_set.append(p.doc_id)

                _, novelty_ratio, ingest_op = workspace.ingest(retrieved_passages)
                turn_lat.workspace_ms += ingest_op.latency_ms
                turn_ops.append(ingest_op)

            # Deliver passages to context for non-DSL modes
            if not use_dsl:
                if use_ws:
                    ws_ops_cfg = action_obj.get("workspace_ops") or {}
                    delivered, ws_op_records, ws_warnings = self._run_workspace_pipeline(
                        workspace=workspace,
                        ws_ops_cfg=ws_ops_cfg,
                        fallback_query=query_issued if query_issued != "[workspace_only]" else example.query,
                        context_k=tier.context_k,
                        already_delivered_pids=ever_delivered_pids,
                    )
                    turn_ops.extend(ws_op_records)
                    turn_lat.workspace_ms += sum(op.latency_ms for op in ws_op_records)
                    last_guard_warnings.extend(ws_warnings)
                else:
                    delivered = retrieved_passages[: tier.context_k]

            # Accumulate unique delivered passages across turns
            for p in delivered:
                ever_delivered_pids.add(p.passage_id)
            seen_del = {p.passage_id for p in delivered}
            prior_kept = [p for p in delivered_history if p.passage_id not in seen_del]
            delivered_history = list(delivered) + prior_kept[: tier.context_k]
            for p in delivered:
                if p.doc_id not in delivered_doc_set:
                    delivered_doc_set.append(p.doc_id)

            # Stopping / Budget-Control Decision
            decision: Optional[ControlDecision] = None
            did_search = len(retrieved_passages) > 0
            if controller is not None:
                decision = controller.decide(
                    question=example.query,
                    turn_idx=turn_idx,
                    tier=tier,
                    delivered_passages=delivered_history,
                    novelty_ratio=novelty_ratio,
                    subgoal_coverage=workspace.subgoal_coverage_ratio(),
                    did_search=did_search,
                )
                trace.tool_call_counts["s1_gate"] += 1
                turn_lat.s1_gate_ms += decision.latency_ms

            t_trace = TurnTrace(
                turn_idx=turn_idx,
                query_issued=query_issued,
                cache_hit=cache_hit,
                retrieved_passage_ids=[p.passage_id for p in retrieved_passages],
                retrieved_doc_ids=list(dict.fromkeys(p.doc_id for p in retrieved_passages)),
                delivered_passage_ids=[p.passage_id for p in delivered],
                workspace_ops=turn_ops,
                dsl_code=dsl_code_str,
                dsl_line_traces=dsl_line_traces,
                decision=decision,
                latency=turn_lat,
                prompt_tokens=s2_resp.prompt_tokens + (decision.prompt_tokens if decision else 0),
                completion_tokens=s2_resp.completion_tokens + (decision.completion_tokens if decision else 0),
                estimated_usd=round(
                    s2_resp.estimated_usd + (decision.estimated_usd if decision else 0.0), 6
                ),
            )
            self._accumulate_turn(trace, t_trace)

            if decision is not None and decision.action == "stop":
                break

        # If loop ended via budget cap or S1 early stop without direct answer, synthesize final answer
        if not trace.final_answer:
            synth_resp = self._synthesize_answer(example.query, delivered_history or workspace.all_passages[: tier.context_k])
            trace.tool_call_counts["s2_llm"] += 1
            parsed_synth = parse_agent_json(synth_resp.content)
            trace.final_answer = str(parsed_synth.get("answer", synth_resp.content)).strip()
            trace.citations = [str(c) for c in parsed_synth.get("citations", [])]
            trace.total_latency.s2_llm_ms += synth_resp.latency_ms
            trace.total_prompt_tokens += synth_resp.prompt_tokens
            trace.total_completion_tokens += synth_resp.completion_tokens
            trace.total_estimated_usd = round(trace.total_estimated_usd + synth_resp.estimated_usd, 6)

        trace.retrieved_docids = retrieved_doc_set
        trace.delivered_docids = delivered_doc_set
        return trace

    def _run_workspace_pipeline(
        self,
        *,
        workspace: CandidateWorkspace,
        ws_ops_cfg: Dict[str, Any],
        fallback_query: str,
        context_k: int,
        already_delivered_pids: Optional[set[str]] = None,
    ) -> Tuple[List[Passage], List, List[str]]:
        ops = []
        warnings: List[str] = []
        current = workspace.all_passages
        seen_pids = already_delivered_pids or set()

        # Optional full-doc inspection: prioritize chunks of inspect_doc_id with expanded snippet length
        inspect_doc_id = str(ws_ops_cfg.get("inspect_doc_id") or "").strip()
        inspected: List[Passage] = []
        if inspect_doc_id:
            inspected = [p for p in current if p.doc_id == inspect_doc_id][:2]

        # 1. filter (with drop-rate guard + temporal cutoff)
        must_any = ws_ops_cfg.get("must_include_any") or None
        must_all = ws_ops_cfg.get("must_include_all") or None
        excl = ws_ops_cfg.get("exclude_terms") or None
        if must_any or must_all or excl or workspace.cutoff_year is not None:
            current, f_op = workspace.filter(
                candidates=current,
                must_include_any=must_any,
                must_include_all=must_all,
                exclude_terms=excl,
            )
            ops.append(f_op)
            if f_op.warning:
                warnings.append(f_op.warning)

        # 2. dedupe
        current, d_op = workspace.dedupe(candidates=current, jaccard_threshold=0.80, max_per_doc=2)
        ops.append(d_op)

        # 3. rerank (fetch 2*context_k so diversity selector can reserve half slots for unseen passages!)
        rerank_q = str(ws_ops_cfg.get("rerank_query") or fallback_query).strip()
        reranked, r_op = workspace.rerank(
            subgoal_query=rerank_q,
            candidates=current,
            scorer=self.rerank_scorer,
            batch_scorer=self.batch_rerank_scorer,
            top_k=max(context_k * 2, 16),
        )
        ops.append(r_op)

        # Diversity-aware selection: reserve at least half of context_k for UNSEEN top-ranked passages
        # so newly retrieved evidence docs are never buried behind sticky Turn-1 distractors.
        unseen = [p for p in reranked if p.passage_id not in seen_pids]
        seen_ranked = [p for p in reranked if p.passage_id in seen_pids]
        unseen_quota = max(1, context_k // 2)
        selected: List[Passage] = []
        selected_ids: set[str] = set()
        for p in inspected:
            if p.passage_id not in selected_ids:
                selected.append(p)
                selected_ids.add(p.passage_id)
        for p in unseen[:unseen_quota]:
            if len(selected) >= context_k:
                break
            if p.passage_id not in selected_ids:
                selected.append(p)
                selected_ids.add(p.passage_id)
        for p in reranked:
            if len(selected) >= context_k:
                break
            if p.passage_id not in selected_ids:
                selected.append(p)
                selected_ids.add(p.passage_id)

        # 4. extract (allow larger snippet for explicitly inspected doc)
        focus_terms = ws_ops_cfg.get("focus_terms") or []
        max_chars = 2200 if inspect_doc_id else 900
        selected, e_op = workspace.extract(
            candidates=selected,
            focus_terms=focus_terms,
            max_chars_per_passage=max_chars,
        )
        ops.append(e_op)
        return selected, ops, warnings

    @staticmethod
    def _build_turn_prompt(
        *,
        question: str,
        turn_idx: int,
        max_turns: int,
        seen_queries: Sequence[str],
        delivered: Sequence[Passage],
        workspace: Optional[CandidateWorkspace],
        warnings: Sequence[str],
        dsl_vars: Optional[Dict[str, int]] = None,
    ) -> str:
        lines = [
            f"Question: {question}",
            f"Turn: {turn_idx}/{max_turns}",
            f"Previous queries: {list(seen_queries)}",
        ]
        if workspace is not None:
            uncovered = [sg.description for sg in workspace.uncovered_subgoals()]
            lines.append(
                f"Workspace state: pool_size={workspace.size}, unique_docs={len(workspace.seen_doc_ids)}, "
                f"subgoal_coverage={workspace.subgoal_coverage_ratio():.2f}, uncovered={uncovered}"
            )
        if dsl_vars is not None:
            lines.append(f"Persistent DSL variables (name: count): {dsl_vars}")
        if warnings:
            lines.append(f"Workspace warnings: {list(warnings)}")
        lines.append("Delivered evidence passages:")
        lines.append(_format_passages_for_prompt(delivered))
        lines.append("Decide your next JSON action now.")
        return "\n".join(lines)

    def _synthesize_answer(self, question: str, passages: Sequence[Passage]) -> LLMResponse:
        prompt = (
            f"Question: {question}\n\n"
            f"Evidence Passages:\n{_format_passages_for_prompt(passages)}\n\n"
            "Provide the final grounded JSON answer."
        )
        return self.llm.chat(
            [
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=300,
            json_mode=True,
        )

    @staticmethod
    def _accumulate_turn(trace: RunTrace, turn: TurnTrace) -> None:
        trace.turns.append(turn)
        trace.total_latency.add(turn.latency)
        trace.total_prompt_tokens += turn.prompt_tokens
        trace.total_completion_tokens += turn.completion_tokens
        trace.total_estimated_usd = round(trace.total_estimated_usd + turn.estimated_usd, 6)
