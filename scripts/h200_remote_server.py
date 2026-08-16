#!/usr/bin/env python3
"""Lightweight H200 HTTP GPU Microservice for EviHarness (Cross-Encoder Reranker + Local LoRA S1).

Runs on the H200 server (bound to 127.0.0.1) and accessed from local Mac via SSH port forwarding:
    ssh -N -L 18101:127.0.0.1:18101 <gpu-host>

Endpoints:
    GET  /health   -> {"status": "ok", "reranker": ..., "s1": ...}
    POST /rerank   -> {"query": str, "texts": [str, ...]} -> {"scores": [float, ...], "latency_ms": float}
    POST /score_s1 -> {"question": str, "passages": [{doc_id, text, score}]} -> {"prob": float, "latency_ms": float}
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any, Dict, List

from evi_harness.control import LocalOptionLogitS1Scorer
from evi_harness.retrieval import CrossEncoderReranker
from evi_harness.schemas import Passage


def main() -> None:
    parser = argparse.ArgumentParser(description="EviHarness H200 GPU Microservice (CE Reranker + LoRA S1).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18101)
    parser.add_argument(
        "--reranker-model",
        default="Qwen/Qwen3-Reranker-4B",
    )
    parser.add_argument("--reranker-device", default="cuda:0")
    parser.add_argument("--reranker-batch-size", type=int, default=32)
    parser.add_argument(
        "--s1-base-model",
        default="Qwen/Qwen3-4B",
    )
    parser.add_argument("--s1-lora-path", default=None)
    parser.add_argument("--s1-device", default="cuda:0")
    args = parser.parse_args()

    print(f"[H200 Server] Loading Cross-Encoder: {args.reranker_model} on {args.reranker_device}...", flush=True)
    ce = CrossEncoderReranker(
        model_name_or_path=args.reranker_model,
        device=args.reranker_device,
        batch_size=args.reranker_batch_size,
        max_length=512,
    )
    ce._ensure_loaded()
    print(f"[H200 Server] Cross-Encoder ready (arch={ce.arch}).", flush=True)

    s1 = None
    if args.s1_lora_path:
        print(f"[H200 Server] Loading LoRA S1: base={args.s1_base_model} lora={args.s1_lora_path} on {args.s1_device}...", flush=True)
        s1 = LocalOptionLogitS1Scorer(
            model_path=args.s1_base_model,
            lora_adapter_path=args.s1_lora_path,
            device=args.s1_device,
        )
        s1._ensure_loaded()
        print(f"[H200 Server] LoRA S1 ready (temperature={s1.temperature}).", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "reranker": args.reranker_model,
                        "reranker_arch": ce.arch,
                        "s1_lora": args.s1_lora_path,
                        "s1_temp": s1.temperature if s1 else None,
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            nbytes = int(self.headers.get("Content-Length", "0"))
            req_data = json.loads(self.rfile.read(nbytes).decode("utf-8"))
            t0 = time.perf_counter()
            try:
                if self.path == "/rerank":
                    q = str(req_data.get("query", ""))
                    texts = [str(x) for x in req_data.get("texts", [])]
                    with ce._lock:
                        scores = ce._score_pairs_raw(q, texts)
                    self._send_json(
                        200,
                        {"scores": scores, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )
                elif self.path == "/score_s1":
                    if s1 is None:
                        self._send_json(503, {"error": "s1_not_loaded"})
                        return
                    q = str(req_data.get("question", ""))
                    ps: List[Passage] = [
                        Passage(
                            passage_id=f"r{i}",
                            doc_id=str(p.get("doc_id", f"d{i}")),
                            text=str(p.get("text", "")),
                            score=float(p.get("score", 0.5)),
                            rank=i,
                        )
                        for i, p in enumerate(req_data.get("passages", []), start=1)
                    ]
                    prob = s1.score_sufficiency(q, ps)
                    self._send_json(
                        200,
                        {"prob": prob, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )
                else:
                    self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[H200 Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
