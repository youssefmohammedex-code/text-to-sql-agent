"""Print a Markdown table of every saved run, for docs/experiments.md.

    python -m eval.summarize
"""

from __future__ import annotations

import json

from eval.run_eval import RESULTS


def table() -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))]
    runs = [r for r in runs if "by_difficulty" in r]  # benchmark runs only, not the follow-up runs
    lines = [
        "| Run | Questions | Accuracy | Easy | Medium | Hard | Ran | Fixed by retry | Median s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def pct(v):
        return "–" if v is None else f"{v:.0%}"

    for r in runs:
        d = r["by_difficulty"]
        accuracy = f"**{pct(r['accuracy'])}**"
        if r.get("repeats", 1) > 1:  # mean of several runs, with the range of single runs
            low, high = r["accuracy_range"]
            accuracy += f" ({pct(low)}–{pct(high)}, {r['repeats']} runs)"
        lines.append(
            f"| {r['name']} | {r['questions']} | {accuracy} | {pct(d['easy'])} | {pct(d['medium'])} "
            f"| {pct(d['hard'])} | {pct(r['executed'])} | {r['fixed_by_retry']} | {r['median_seconds']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
