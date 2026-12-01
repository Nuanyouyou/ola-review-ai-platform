from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.tool_router import route_query


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


SAFE_EXAMPLES = [
    "What is the current project status?",
    "Show model performance",
    "What are the main negative topics?",
    "Summarize driver complaints with evidence",
    "What are the current limitations?",
]


def run_demo(queries: list[str]) -> list[dict]:
    return [route_query(query) for query in queries]


def main() -> None:
    configure_stdout()
    queries = sys.argv[1:] or SAFE_EXAMPLES
    results = run_demo(queries)
    output = results[0] if len(results) == 1 else results
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
