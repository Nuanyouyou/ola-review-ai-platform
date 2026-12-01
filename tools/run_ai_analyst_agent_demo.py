from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai_analyst_agent import run_ai_analyst_agent


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


SAFE_EXAMPLES = [
    "展示模型表现",
    "当前项目有哪些边界？",
    "今天广州天气怎么样？",
]


def run_demo(queries: list[str]) -> list[dict]:
    return [run_ai_analyst_agent(query) for query in queries]


def main() -> None:
    configure_stdout()
    queries = sys.argv[1:] or SAFE_EXAMPLES
    results = run_demo(queries)
    output = results[0] if len(results) == 1 else results
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
