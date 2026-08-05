from __future__ import annotations

import ast
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from evi_harness.retrieval.base import BaseRetriever
from evi_harness.schemas import Passage, WorkspaceOpRecord
from evi_harness.telemetry import StageTimer
from evi_harness.workspace.pool import CandidateWorkspace


class DSLSecurityError(RuntimeError):
    """Raised when a DSL program attempts any disallowed AST node, import, or attribute escape."""


class DSLExecutionError(RuntimeError):
    """Raised on runtime type/argument/limit violations inside WorkspaceDSL."""


@dataclass
class DSLLineTrace:
    line_no: int
    source: str
    assigned_var: Optional[str]
    result_type: str
    result_count: Optional[int] = None
    latency_ms: float = 0.0
    warning: Optional[str] = None


@dataclass
class DSLExecutionResult:
    ok: bool
    delivered: List[Passage] = field(default_factory=list)
    retrieved_passages: List[Passage] = field(default_factory=list)
    queries_issued: List[str] = field(default_factory=list)
    cache_hits: int = 0
    retrieval_ms: float = 0.0
    workspace_ms: float = 0.0
    novelty_ratio: float = 0.0
    ops: List[WorkspaceOpRecord] = field(default_factory=list)
    line_traces: List[DSLLineTrace] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    variable_summary: Dict[str, int] = field(default_factory=dict)
    error: Optional[str] = None


# Strictly whitelisted AST node types (NO Import, Attribute, Lambda, Loop, Comprehension, Exec, Eval)
_ALLOWED_AST_NODES = (
    ast.Module,
    ast.Assign,
    ast.Expr,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.UnaryOp,
    ast.USub,
    ast.BinOp,
    ast.BitOr,   # union: a | b
    ast.BitAnd,  # intersect: a & b
    ast.Sub,     # difference: a - b
    ast.keyword,
)


_ALLOWED_FUNCTION_NAMES = frozenset(
    {
        "retrieve",
        "filter",
        "dedupe",
        "rerank",
        "unseen_only",
        "union",
        "intersect",
        "group_by_doc",
        "inspect",
        "extract",
        "deliver",
    }
)
_RESERVED_VAR_NAMES = frozenset({"pool", "unseen"}) | _ALLOWED_FUNCTION_NAMES


def _merge_union(a: Sequence[Passage], b: Sequence[Passage]) -> List[Passage]:
    merged: Dict[str, Passage] = {}
    for p in list(a) + list(b):
        prev = merged.get(p.passage_id)
        if prev is None or p.score > prev.score:
            merged[p.passage_id] = p
    return sorted(merged.values(), key=lambda p: p.score, reverse=True)


def _merge_intersect(a: Sequence[Passage], b: Sequence[Passage]) -> List[Passage]:
    """Document-level / passage-level intersection for multi-hop constraint bridging.

    Matches passages whose `passage_id` OR `doc_id` appears in both candidate sets,
    keeping the highest-scored passages from both branches.
    """
    b_pids = {p.passage_id for p in b}
    b_docs = {p.doc_id for p in b}
    a_docs = {p.doc_id for p in a}
    kept: Dict[str, Passage] = {}
    for p in a:
        if p.passage_id in b_pids or p.doc_id in b_docs:
            kept[p.passage_id] = p
    for p in b:
        if p.doc_id in a_docs:
            prev = kept.get(p.passage_id)
            if prev is None or p.score > prev.score:
                kept[p.passage_id] = p
    return sorted(kept.values(), key=lambda p: p.score, reverse=True)


def _merge_diff(a: Sequence[Passage], b: Sequence[Passage]) -> List[Passage]:
    b_pids = {p.passage_id for p in b}
    return [p for p in a if p.passage_id not in b_pids]


class WorkspaceDSLExecutor:
    """Safe AST-sandboxed Programmatic Search Agent (PSA) DSL interpreter.

    Implements composable multi-step executable candidate computations over a
    persistent session workspace (`arXiv:2610.06689`), with:
    - Strict AST node whitelist (zero `eval`/`exec`, zero attribute/dunder access).
    - Persistent cross-turn named candidate variables (`pool`, `unseen`, user vars).
    - Composable set algebra (`|` union, `&` doc-bridged intersect, `-` diff).
    - Full line-by-line telemetry, drop-rate recovery guards, temporal cutoff,
      and diversity-aware `deliver()` presentation.
    """

    def __init__(
        self,
        *,
        workspace: CandidateWorkspace,
        retriever: BaseRetriever,
        rerank_scorer: Optional[Callable[[str, Passage], float]] = None,
        batch_rerank_scorer: Optional[Callable[[str, Sequence[Passage]], Sequence[float]]] = None,
        default_retrieve_k: int = 50,
        default_context_k: int = 8,
        max_statements: int = 10,
        max_retrievals_per_program: int = 2,
        max_exec_seconds: float = 25.0,
    ) -> None:
        self.workspace = workspace
        self.retriever = retriever
        self.rerank_scorer = rerank_scorer
        self.batch_rerank_scorer = batch_rerank_scorer
        self.default_retrieve_k = default_retrieve_k
        self.default_context_k = default_context_k
        self.max_statements = max_statements
        self.max_retrievals_per_program = max_retrievals_per_program
        self.max_exec_seconds = max_exec_seconds

        # Cross-turn persistent variable environment (stores named List[Passage] slices)
        self._env: Dict[str, Any] = {}
        self.ever_delivered_pids: Set[str] = set()

    @property
    def variable_summary(self) -> Dict[str, int]:
        summary: Dict[str, int] = {"pool": self.workspace.size}
        for name, val in sorted(self._env.items()):
            if isinstance(val, list):
                summary[name] = len(val)
        return summary

    def validate_ast(self, code: str) -> ast.Module:
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            raise DSLExecutionError(f"DSL syntax error at line {exc.lineno}: {exc.msg}") from exc

        if len(tree.body) == 0:
            raise DSLExecutionError("DSL program is empty.")
        if len(tree.body) > self.max_statements:
            raise DSLSecurityError(
                f"DSL program exceeds max_statements={self.max_statements} (got {len(tree.body)})."
            )

        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_AST_NODES):
                raise DSLSecurityError(
                    f"Disallowed AST construct '{type(node).__name__}' in WorkspaceDSL."
                )
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                raise DSLSecurityError(f"Private/dunder identifier '{node.id}' is forbidden.")
            if isinstance(node, ast.Assign):
                if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                    raise DSLSecurityError("Only simple single-variable assignments (`x = ...`) are allowed.")
                if node.targets[0].id in _RESERVED_VAR_NAMES:
                    raise DSLSecurityError(f"Cannot overwrite reserved identifier '{node.targets[0].id}'.")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise DSLSecurityError("Only direct whitelisted function calls are allowed (no method chaining).")
                if node.func.id not in _ALLOWED_FUNCTION_NAMES:
                    raise DSLSecurityError(
                        f"Disallowed function call '{node.func.id}'. Allowed: {sorted(_ALLOWED_FUNCTION_NAMES)}"
                    )
        return tree

    def execute(self, code: str) -> DSLExecutionResult:
        res = DSLExecutionResult(ok=True)
        try:
            tree = self.validate_ast(code)
        except (DSLSecurityError, DSLExecutionError) as exc:
            res.ok = False
            res.error = str(exc)
            res.variable_summary = self.variable_summary
            return res

        source_lines = code.splitlines()
        t_start = time.perf_counter()
        retrievals_in_program = 0
        novelties: List[float] = []
        explicit_delivered: Optional[List[Passage]] = None
        last_value: Any = None

        def _ensure_passages(obj: Any, arg_name: str) -> List[Passage]:
            if isinstance(obj, list) and all(isinstance(x, Passage) for x in obj):
                return obj
            raise DSLExecutionError(f"Expected a passage list for '{arg_name}', got {type(obj).__name__}.")

        def _as_str_list(val: Any) -> Optional[List[str]]:
            if val is None:
                return None
            if isinstance(val, str):
                return [val] if val.strip() else None
            if isinstance(val, (list, tuple)):
                cleaned = [str(v) for v in val if str(v).strip()]
                return cleaned or None
            raise DSLExecutionError(f"Expected string or list of strings, got {type(val).__name__}.")

        # ---- Whitelisted DSL Primitives ----
        def fn_retrieve(query: str, k: Optional[int] = None) -> List[Passage]:
            nonlocal retrievals_in_program
            if retrievals_in_program >= self.max_retrievals_per_program:
                raise DSLExecutionError(
                    f"Exceeded max_retrievals_per_program={self.max_retrievals_per_program}."
                )
            q_str = str(query).strip()
            if not q_str:
                raise DSLExecutionError("retrieve(query) requires a non-empty query string.")
            top_k = min(100, max(1, int(k if k is not None else self.default_retrieve_k)))
            retrievals_in_program += 1
            ret_res = self.retriever.search(q_str, top_k=top_k)
            res.retrieval_ms += ret_res.latency_ms
            if ret_res.cache_hit:
                res.cache_hits += 1
            res.queries_issued.append(q_str)
            res.retrieved_passages.extend(ret_res.passages)

            _, nov, ingest_op = self.workspace.ingest(ret_res.passages)
            novelties.append(nov)
            res.workspace_ms += ingest_op.latency_ms
            res.ops.append(ingest_op)
            return list(ret_res.passages)

        def fn_filter(
            candidates: Optional[List[Passage]] = None,
            *,
            any: Any = None,
            all: Any = None,
            exclude: Any = None,
            max_year: Optional[int] = None,
            min_score: Optional[float] = None,
        ) -> List[Passage]:
            src = self.workspace.all_passages if candidates is None else _ensure_passages(candidates, "candidates")
            kept, op = self.workspace.filter(
                candidates=src,
                must_include_any=_as_str_list(any),
                must_include_all=_as_str_list(all),
                exclude_terms=_as_str_list(exclude),
                max_year=int(max_year) if max_year is not None else None,
                min_score=float(min_score) if min_score is not None else None,
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            if op.warning:
                res.warnings.append(op.warning)
            return kept

        def fn_dedupe(
            candidates: Optional[List[Passage]] = None,
            *,
            sim: float = 0.80,
            max_per_doc: int = 2,
        ) -> List[Passage]:
            src = self.workspace.all_passages if candidates is None else _ensure_passages(candidates, "candidates")
            kept, op = self.workspace.dedupe(
                candidates=src,
                jaccard_threshold=float(sim),
                max_per_doc=max(1, int(max_per_doc)),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return kept

        def fn_rerank(
            candidates: List[Passage],
            query: str,
            k: int = 16,
        ) -> List[Passage]:
            src = _ensure_passages(candidates, "candidates")
            top_k = min(60, max(1, int(k)))
            reranked, op = self.workspace.rerank(
                subgoal_query=str(query),
                candidates=src,
                scorer=self.rerank_scorer,
                batch_scorer=self.batch_rerank_scorer,
                top_k=top_k,
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return reranked

        def fn_unseen_only(candidates: Optional[List[Passage]] = None) -> List[Passage]:
            timer = StageTimer()
            src = self.workspace.all_passages if candidates is None else _ensure_passages(candidates, "candidates")
            with timer.measure():
                kept = [p for p in src if p.passage_id not in self.ever_delivered_pids]
            op = WorkspaceOpRecord(
                op_name="unseen_only",
                params={},
                input_count=len(src),
                output_count=len(kept),
                dropped_count=len(src) - len(kept),
                drop_rate=round((len(src) - len(kept)) / len(src), 4) if src else 0.0,
                latency_ms=round(timer.elapsed_ms, 3),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return kept

        def fn_union(a: List[Passage], b: List[Passage]) -> List[Passage]:
            timer = StageTimer()
            pa, pb = _ensure_passages(a, "a"), _ensure_passages(b, "b")
            with timer.measure():
                out = _merge_union(pa, pb)
            op = WorkspaceOpRecord(
                op_name="union",
                params={"left": len(pa), "right": len(pb)},
                input_count=len(pa) + len(pb),
                output_count=len(out),
                latency_ms=round(timer.elapsed_ms, 3),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return out

        def fn_intersect(a: List[Passage], b: List[Passage]) -> List[Passage]:
            timer = StageTimer()
            pa, pb = _ensure_passages(a, "a"), _ensure_passages(b, "b")
            with timer.measure():
                out = _merge_intersect(pa, pb)
            op = WorkspaceOpRecord(
                op_name="intersect",
                params={"left": len(pa), "right": len(pb)},
                input_count=len(pa) + len(pb),
                output_count=len(out),
                latency_ms=round(timer.elapsed_ms, 3),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return out

        def fn_group_by_doc(
            candidates: Optional[List[Passage]] = None,
            max_per_doc: int = 1,
        ) -> List[Passage]:
            timer = StageTimer()
            src = self.workspace.all_passages if candidates is None else _ensure_passages(candidates, "candidates")
            cap = max(1, int(max_per_doc))
            counts: Dict[str, int] = {}
            out: List[Passage] = []
            with timer.measure():
                for p in sorted(src, key=lambda x: x.score, reverse=True):
                    if counts.get(p.doc_id, 0) < cap:
                        out.append(p)
                        counts[p.doc_id] = counts.get(p.doc_id, 0) + 1
            op = WorkspaceOpRecord(
                op_name="group_by_doc",
                params={"max_per_doc": cap},
                input_count=len(src),
                output_count=len(out),
                dropped_count=len(src) - len(out),
                drop_rate=round((len(src) - len(out)) / len(src), 4) if src else 0.0,
                latency_ms=round(timer.elapsed_ms, 3),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return out

        def fn_inspect(doc_id: str, max_chars: int = 2200) -> List[Passage]:
            timer = StageTimer()
            did = str(doc_id).strip()
            with timer.measure():
                hits = [p for p in self.workspace.all_passages if p.doc_id == did][:3]
                out = [
                    Passage(
                        passage_id=p.passage_id,
                        doc_id=p.doc_id,
                        text=p.text[: min(3000, max(200, int(max_chars)))],
                        score=p.score,
                        rank=idx,
                        source_query=p.source_query,
                        extracted_years=list(p.extracted_years),
                        metadata={**p.metadata, "inspected": True},
                    )
                    for idx, p in enumerate(hits, start=1)
                ]
            op = WorkspaceOpRecord(
                op_name="inspect",
                params={"doc_id": did, "max_chars": max_chars},
                input_count=self.workspace.size,
                output_count=len(out),
                latency_ms=round(timer.elapsed_ms, 3),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return out

        def fn_extract(
            candidates: List[Passage],
            focus: Any = None,
            max_chars: int = 900,
        ) -> List[Passage]:
            src = _ensure_passages(candidates, "candidates")
            out, op = self.workspace.extract(
                candidates=src,
                focus_terms=_as_str_list(focus),
                max_chars_per_passage=min(2400, max(200, int(max_chars))),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            return out

        def fn_deliver(
            candidates: List[Passage],
            k: Optional[int] = None,
            min_unseen: Optional[int] = None,
        ) -> List[Passage]:
            nonlocal explicit_delivered
            timer = StageTimer()
            src = _ensure_passages(candidates, "candidates")
            target_k = min(20, max(1, int(k if k is not None else self.default_context_k)))
            quota = int(min_unseen) if min_unseen is not None else max(1, target_k // 2)

            with timer.measure():
                unseen = [p for p in src if p.passage_id not in self.ever_delivered_pids]
                selected: List[Passage] = []
                sel_ids: Set[str] = set()
                # 1. Preserve explicitly inspected chunks first
                for p in src:
                    if p.metadata.get("inspected") and p.passage_id not in sel_ids and len(selected) < target_k:
                        selected.append(p)
                        sel_ids.add(p.passage_id)
                # 2. When selecting from a larger candidate set (`len(src) > target_k`), pin top-2
                #    unseen high-BM25 lexical anchors from `src` (respecting user filters & temporal cutoff!)
                #    so exact-match BM25 hits are never demoted by neural reranking.
                if len(src) > target_k:
                    bm25_unseen = [
                        p
                        for p in sorted(
                            src,
                            key=lambda x: self.workspace._pool[x.passage_id].score
                            if x.passage_id in self.workspace._pool
                            else x.score,
                            reverse=True,
                        )
                        if p.passage_id not in self.ever_delivered_pids
                    ]
                    bm25_anchored = 0
                    for p in bm25_unseen:
                        if bm25_anchored >= 2 or len(selected) >= target_k:
                            break
                        if p.passage_id not in sel_ids:
                            selected.append(p)
                            sel_ids.add(p.passage_id)
                            bm25_anchored += 1
                # 3. Fill unseen semantic-reranked quota
                for p in unseen[:quota]:
                    if len(selected) >= target_k:
                        break
                    if p.passage_id not in sel_ids:
                        selected.append(p)
                        sel_ids.add(p.passage_id)
                # 4. Fill remaining slots from reranked order
                for p in src:
                    if len(selected) >= target_k:
                        break
                    if p.passage_id not in sel_ids:
                        selected.append(p)
                        sel_ids.add(p.passage_id)

            op = WorkspaceOpRecord(
                op_name="deliver",
                params={"k": target_k, "min_unseen": quota},
                input_count=len(src),
                output_count=len(selected),
                latency_ms=round(timer.elapsed_ms, 3),
            )
            res.workspace_ms += op.latency_ms
            res.ops.append(op)
            explicit_delivered = selected
            return selected

        builtins_map: Dict[str, Callable[..., Any]] = {
            "retrieve": fn_retrieve,
            "filter": fn_filter,
            "dedupe": fn_dedupe,
            "rerank": fn_rerank,
            "unseen_only": fn_unseen_only,
            "union": fn_union,
            "intersect": fn_intersect,
            "group_by_doc": fn_group_by_doc,
            "inspect": fn_inspect,
            "extract": fn_extract,
            "deliver": fn_deliver,
        }

        def _eval_expr(node: ast.AST) -> Any:
            if (time.perf_counter() - t_start) > self.max_exec_seconds:
                raise DSLExecutionError(f"DSL execution exceeded timeout ({self.max_exec_seconds}s).")

            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                val = _eval_expr(node.operand)
                if not isinstance(val, (int, float)):
                    raise DSLExecutionError("Unary minus only allowed on numbers.")
                return -val
            if isinstance(node, ast.List):
                return [_eval_expr(elt) for elt in node.elts]
            if isinstance(node, ast.Tuple):
                return tuple(_eval_expr(elt) for elt in node.elts)
            if isinstance(node, ast.Dict):
                return {_eval_expr(k): _eval_expr(v) for k, v in zip(node.keys, node.values) if k is not None}
            if isinstance(node, ast.Name):
                if node.id == "pool":
                    return self.workspace.all_passages
                if node.id == "unseen":
                    return [p for p in self.workspace.all_passages if p.passage_id not in self.ever_delivered_pids]
                if node.id in self._env:
                    return self._env[node.id]
                raise DSLExecutionError(f"Undefined variable '{node.id}'. Available: {sorted(self.variable_summary)}")
            if isinstance(node, ast.Subscript):
                target = _eval_expr(node.value)
                if not isinstance(target, (list, tuple, str)):
                    raise DSLExecutionError("Subscript only allowed on list/tuple/str.")
                sl = node.slice
                if isinstance(sl, ast.Slice):
                    lo = _eval_expr(sl.lower) if sl.lower is not None else None
                    hi = _eval_expr(sl.upper) if sl.upper is not None else None
                    st = _eval_expr(sl.step) if sl.step is not None else None
                    return target[slice(lo, hi, st)]
                idx = _eval_expr(sl)
                return target[idx]
            if isinstance(node, ast.BinOp):
                left = _ensure_passages(_eval_expr(node.left), "left")
                right = _ensure_passages(_eval_expr(node.right), "right")
                if isinstance(node.op, ast.BitOr):
                    return fn_union(left, right)
                if isinstance(node.op, ast.BitAnd):
                    return fn_intersect(left, right)
                if isinstance(node.op, ast.Sub):
                    return _merge_diff(left, right)
                raise DSLSecurityError(f"Disallowed binary operator '{type(node.op).__name__}'.")
            if isinstance(node, ast.Call):
                assert isinstance(node.func, ast.Name)
                fname = node.func.id
                if fname not in builtins_map:
                    raise DSLSecurityError(
                        f"Unknown or disallowed function '{fname}'. Allowed: {sorted(builtins_map)}"
                    )
                pos_args = [_eval_expr(a) for a in node.args]
                kw_args = {kw.arg: _eval_expr(kw.value) for kw in node.keywords if kw.arg is not None}
                return builtins_map[fname](*pos_args, **kw_args)

            raise DSLSecurityError(f"Disallowed expression '{type(node).__name__}'.")

        try:
            for stmt in tree.body:
                line_no = getattr(stmt, "lineno", 0)
                src_line = source_lines[line_no - 1].strip() if 1 <= line_no <= len(source_lines) else ""
                timer = StageTimer()
                prev_warn_cnt = len(res.warnings)

                with timer.measure():
                    if isinstance(stmt, ast.Assign):
                        target_name = stmt.targets[0].id  # type: ignore[attr-defined]
                        if target_name in ("pool", "unseen") or target_name in builtins_map:
                            raise DSLSecurityError(f"Cannot overwrite reserved name '{target_name}'.")
                        val = _eval_expr(stmt.value)
                        self._env[target_name] = val
                        last_value = val
                        assigned_var: Optional[str] = target_name
                    elif isinstance(stmt, ast.Expr):
                        val = _eval_expr(stmt.value)
                        last_value = val
                        assigned_var = None
                    else:
                        raise DSLSecurityError(f"Disallowed statement '{type(stmt).__name__}'.")

                new_warn = res.warnings[-1] if len(res.warnings) > prev_warn_cnt else None
                res.line_traces.append(
                    DSLLineTrace(
                        line_no=line_no,
                        source=src_line,
                        assigned_var=assigned_var,
                        result_type=type(last_value).__name__,
                        result_count=len(last_value) if isinstance(last_value, list) else None,
                        latency_ms=round(timer.elapsed_ms, 3),
                        warning=new_warn,
                    )
                )

            # Determine final delivered passages (explicit deliver() wins; else last passage-list expression)
            if explicit_delivered is not None:
                delivered = explicit_delivered
            elif isinstance(last_value, list) and all(isinstance(x, Passage) for x in last_value):
                delivered = fn_deliver(last_value, k=self.default_context_k)
            else:
                delivered = fn_deliver(self.workspace.all_passages, k=self.default_context_k)

            # Auto-extract compact snippets if not already extracted/inspected
            need_extract = [p for p in delivered if not p.metadata.get("extracted") and not p.metadata.get("inspected")]
            if need_extract:
                delivered = [
                    Passage(
                        passage_id=p.passage_id,
                        doc_id=p.doc_id,
                        text=p.text[:900] if not p.metadata.get("inspected") else p.text,
                        score=p.score,
                        rank=p.rank,
                        source_query=p.source_query,
                        extracted_years=list(p.extracted_years),
                        metadata=dict(p.metadata),
                    )
                    for p in delivered
                ]

            for p in delivered:
                self.ever_delivered_pids.add(p.passage_id)

            res.delivered = delivered
            res.novelty_ratio = (sum(novelties) / len(novelties)) if novelties else 0.0
            res.variable_summary = self.variable_summary
        except (DSLSecurityError, DSLExecutionError, TypeError, ValueError, IndexError) as exc:
            res.ok = False
            res.error = f"{type(exc).__name__}: {exc}"
            res.variable_summary = self.variable_summary

        return res
