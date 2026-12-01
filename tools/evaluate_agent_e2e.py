from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluate_agent_e2e import (
    V2_E2E_REPORT_ZH_PATH,
    V2_E2E_RESULTS_JSON_PATH,
    V2_E2E_TRACE_LOG_PATH,
    run_agent_e2e_evaluation,
    write_agent_e2e_outputs,
)


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Run V2.3 30-scenario End-to-End RAG & LangGraph Agent Evaluation with JSONL tracing."
    )
    parser.add_argument(
        "--retrieval-strategy",
        default="hybrid_rerank_filter",
        choices=["dense", "hybrid", "hybrid_rerank", "hybrid_rerank_filter"],
    )
    parser.add_argument("--mode", default="deterministic_mock", choices=["deterministic_mock", "api"])
    parser.add_argument("--allow-external-api", action="store_true")
    parser.add_argument("--enable-llm-judge", action="store_true")
    parser.add_argument("--trace-log", type=Path, default=V2_E2E_TRACE_LOG_PATH)
    args = parser.parse_args()

    payload = run_agent_e2e_evaluation(
        retrieval_strategy=args.retrieval_strategy,
        mode=args.mode,
        allow_external_api=args.allow_external_api,
        enable_llm_judge=args.enable_llm_judge,
        trace_log_path=args.trace_log,
    )
    write_agent_e2e_outputs(
        payload,
        json_path=V2_E2E_RESULTS_JSON_PATH,
        report_path=V2_E2E_REPORT_ZH_PATH,
    )
    summary = {
        k: payload[k]
        for k in [
            "phase",
            "mode",
            "retrieval_strategy",
            "total_cases",
            "overall_pass_rate",
            "tool_selection_accuracy",
            "multi_step_task_success_rate",
            "multi_turn_memory_resolution_rate",
            "citation_validity_rate",
            "deterministic_faithfulness_rate",
            "refusal_accuracy",
            "self_correction_recovery_rate",
            "external_api_called_count",
            "sensitive_leakage_count",
            "llm_judge_executed",
            "failed_cases",
            "trace_summary",
        ]
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
