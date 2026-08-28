from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Tuple


def render_evidential_dag_svg(
    audit: Dict[str, Any],
    *,
    width: int = 980,
    max_docs: int = 12,
) -> str:
    """Render a zero-dependency layered SVG Evidential Query Graph (Question -> Turns -> Docs -> Claims -> Answer).

    Prioritizes ground-truth evidence and delivered docs when truncating large doc pools for visual clarity.
    """
    nodes = list(audit.get("nodes", []))
    edges = list(audit.get("edges", []))

    q_nodes = [n for n in nodes if n.get("node_type") == "question"][:1]
    t_nodes = [n for n in nodes if n.get("node_type") == "query"][:8]
    raw_docs = [n for n in nodes if n.get("node_type") == "doc"]
    c_nodes = [n for n in nodes if n.get("node_type") == "claim"][:6]
    a_nodes = [n for n in nodes if n.get("node_type") == "answer"][:1]

    # Prioritize ground-truth gold/evidence and delivered docs so key signal is never hidden
    def _doc_priority(n: Dict[str, Any]) -> Tuple[int, int, int]:
        md = n.get("metadata") or {}
        return (
            1 if md.get("is_gold_evidence") else 0,
            1 if md.get("is_ground_truth_evidence") else 0,
            1 if md.get("delivered") else 0,
        )

    raw_docs.sort(key=_doc_priority, reverse=True)
    d_nodes = raw_docs[:max_docs]

    layers: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("Question", q_nodes),
        ("Search / DSL Turns", t_nodes),
        ("Retrieved / Delivered Docs", d_nodes),
    ]
    if c_nodes:
        layers.append(("Atomic Claims", c_nodes))
    layers.append(("Final Answer", a_nodes))

    max_col = max((len(col) for _, col in layers), default=1)
    height = max(320, 74 + max_col * 46)
    col_count = len(layers)
    pad_x = 24
    col_gap = (width - 2 * pad_x) / max(1, col_count)
    box_w = min(172, int(col_gap - 24))
    box_h = 34

    positions: Dict[str, Tuple[float, float]] = {}
    visible_ids = set()

    for c_idx, (_, col_nodes) in enumerate(layers):
        cx = pad_x + c_idx * col_gap + col_gap / 2.0
        n_items = max(1, len(col_nodes))
        usable_h = height - 68
        step_y = usable_h / n_items
        for r_idx, node in enumerate(col_nodes):
            cy = 52 + step_y * r_idx + step_y / 2.0
            nid = str(node["node_id"])
            positions[nid] = (cx, cy)
            visible_ids.add(nid)

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;">',
        "<defs>"
        '<marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/></marker>'
        '<marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/></marker>'
        '<marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#4f46e5"/></marker>'
        "</defs>",
    ]

    # Column headers
    for c_idx, (title, _) in enumerate(layers):
        cx = pad_x + c_idx * col_gap + col_gap / 2.0
        svg.append(
            f'<text x="{cx:.1f}" y="26" text-anchor="middle" font-family="system-ui,sans-serif" '
            f'font-size="11" font-weight="700" fill="#475569">{escape(title)}</text>'
        )

    # Edges
    seen_edges = set()
    for e in edges:
        src = str(e.get("source"))
        tgt = str(e.get("target"))
        et = str(e.get("edge_type", ""))
        if src not in visible_ids or tgt not in visible_ids:
            continue
        if (src, tgt, et) in seen_edges:
            continue
        seen_edges.add((src, tgt, et))
        x1, y1 = positions[src]
        x2, y2 = positions[tgt]
        sx, tx = x1 + box_w / 2.0, x2 - box_w / 2.0
        mx = (sx + tx) / 2.0
        if et in ("delivers_doc", "supports_claim"):
            stroke, sw, marker, dash = "#059669", "1.8", "url(#arr-green)", ""
        elif et in ("cites_doc", "composes_answer"):
            stroke, sw, marker, dash = "#4f46e5", "1.8", "url(#arr-blue)", ""
        else:
            stroke, sw, marker, dash = "#cbd5e1", "1.1", "url(#arr-gray)", 'stroke-dasharray="3,2"'
        svg.append(
            f'<path d="M {sx:.1f} {y1:.1f} C {mx:.1f} {y1:.1f}, {mx:.1f} {y2:.1f}, {tx:.1f} {y2:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw}" {dash} marker-end="{marker}"/>'
        )

    # Nodes
    for _, col_nodes in layers:
        for node in col_nodes:
            nid = str(node["node_id"])
            ntype = str(node.get("node_type", ""))
            md = node.get("metadata") or {}
            cx, cy = positions[nid]
            x = cx - box_w / 2.0
            y = cy - box_h / 2.0

            fill, stroke, text_col = "#f8fafc", "#64748b", "#0f172a"
            sub = ""
            if ntype == "question":
                fill, stroke, text_col = "#eef2ff", "#4f46e5", "#1e1b4b"
                sub = "Query"
            elif ntype == "query":
                fill, stroke, text_col = "#f0f9ff", "#0284c7", "#0c4a6e"
                conf = md.get("s1_confidence")
                act = md.get("decision_action") or ""
                sub = f"S1={conf:.2f} {act}" if isinstance(conf, (int, float)) else (act or "turn")
            elif ntype == "doc":
                if md.get("is_ground_truth_evidence") and md.get("delivered"):
                    fill, stroke, text_col = "#ecfdf5", "#059669", "#064e3b"
                    sub = "GT Ev · Delivered"
                elif md.get("is_ground_truth_evidence"):
                    fill, stroke, text_col = "#fffbeb", "#d97706", "#78350f"
                    sub = "GT Ev · Truncated"
                elif md.get("delivered"):
                    fill, stroke, text_col = "#f1f5f9", "#475569", "#1e293b"
                    sub = "Delivered"
                else:
                    fill, stroke, text_col = "#f8fafc", "#cbd5e1", "#64748b"
                    sub = "Pool only"
            elif ntype == "claim":
                if md.get("supported"):
                    fill, stroke, text_col = "#ecfdf5", "#10b981", "#065f46"
                    sub = f"Supported ({md.get('grounding_score', 0):.2f})"
                else:
                    fill, stroke, text_col = "#fef2f2", "#dc2626", "#7f1d1d"
                    sub = f"Unsupported ({md.get('grounding_score', 0):.2f})"
            elif ntype == "answer":
                fill, stroke, text_col = "#faf5ff", "#7c3aed", "#3b0764"
                sub = "Final Output"

            raw_lbl = str(node.get("label", nid)).replace("\n", " ").strip()
            short_lbl = (raw_lbl[:20] + "...") if len(raw_lbl) > 22 else raw_lbl
            svg.append(
                f'<g><rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="7" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
                f'<text x="{cx:.1f}" y="{cy - 2:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" '
                f'font-size="10.5" font-weight="600" fill="{text_col}">{escape(short_lbl)}</text>'
                f'<text x="{cx:.1f}" y="{cy + 11:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" '
                f'font-size="8.8" fill="#64748b">{escape(sub[:24])}</text></g>'
            )

    svg.append("</svg>")
    return "\n".join(svg)
