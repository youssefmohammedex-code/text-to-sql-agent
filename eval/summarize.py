"""Print a Markdown table of every saved run, for the README.

    python -m eval.summarize
"""

from __future__ import annotations

import json

from eval.run_eval import RESULTS


def table() -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))]
    lines = [
        "| Run | Questions | Accuracy | Easy | Medium | Hard | Ran | Fixed by retry | Median s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def pct(v):
        return "–" if v is None else f"{v:.0%}"

    for r in runs:
        d = r["by_difficulty"]
        lines.append(
            f"| {r['name']} | {r['questions']} | **{pct(r['accuracy'])}** | {pct(d['easy'])} | {pct(d['medium'])} "
            f"| {pct(d['hard'])} | {pct(r['executed'])} | {r['fixed_by_retry']} | {r['median_seconds']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
