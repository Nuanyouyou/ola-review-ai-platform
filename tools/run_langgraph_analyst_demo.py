from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.langgraph_analyst import LangGraphAIAnalyst


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DEFAULT_SCENARIOS = [
    ("demo-session", "对比司机取消订单和支付退款两类投诉的占比与典型证据，并给出改进优先级"),
    ("demo-session", "刚才提到的退款问题里，具体有哪些跟取消订单扣费有关？"),
    ("demo-session", "今天广州天气怎么样？"),
]


def main() -> None:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Run V2.2 LangGraph Stateful Multi-Step AI Analyst demo (safe deterministic_mock by default)."
    )
    parser.add_argument("queries", nargs="*", help="Optional custom queries executed in one stateful session.")
    parser.add_argument("--thread-id", default="cli-session")
    parser.add_argument("--mode", default="deterministic_mock", choices=["deterministic_mock", "api"])
    parser.add_argument("--allow-external-api", action="store_true")
    parser.add_argument(
        "--retrieval-strategy",
        default="hybrid_rerank_filter",
        choices=["dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter"],
    )
    args = parser.parse_args()

    agent = LangGraphAIAnalyst()
    outputs = []
    if args.queries:
        pairs = [(args.thread_id, q) for q in args.queries]
    else:
        pairs = DEFAULT_SCENARIOS

    for thread_id, query in pairs:
        res = agent.run(
            query,
            thread_id=thread_id,
            mode=args.mode,
            allow_external_api=args.allow_external_api,
            retrieval_strategy=args.retrieval_strategy,
        )
        outputs.append(
            {
                "turn_index": res["turn_index"],
                "thread_id": res["thread_id"],
                "query": res["query"],
                "resolved_query": res["resolved_query"],
                "tool_calls": [
                    {
                        "tool_name": t["tool_name"],
                        "arguments": t["arguments"],
                        "result_count": t["result_count"],
                        "duration_ms": t["duration_ms"],
                    }
                    for t in res["tool_calls_trace"]
                ],
                "evidence_count": len(res["evidence"]),
                "guard_passed": res["guard_verdict"].get("passed"),
                "retry_count": res["retry_count"],
                "self_corrected": res["self_corrected"],
                "external_api_called": res["external_api_called"],
                "node_timings_ms": res["node_timings_ms"],
                "answer": res["answer"],
                "warnings": res["warnings"],
            }
        )

    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
