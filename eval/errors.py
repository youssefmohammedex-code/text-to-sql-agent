"""Error analysis: why the agent got each held-out question wrong.

Every question that wasn't right in all runs of a held-out set is labeled by hand with its main cause,
after reading the SQL the model wrote (eval/results/<run>.jsonl). A test checks that every such
question has a label, so the table can't silently go stale.

    python -m eval.errors       # Markdown table for docs/experiments.md
"""

from __future__ import annotations

import json

from eval.run_eval import RESULTS

# The held-out runs with the default settings of their time (test before the shape check existed).
RUNS = {"test": "qwen2.5_3b-test", "test2": "qwen2.5_3b-test2-x3", "test3": "qwen2.5_3b-test3-x3",
        "chinook": "qwen2.5_3b-chinook-x3-nofewshot-ctx8192"}

CAUSES = {
    "ties": "Ties and rankings: kept every row, or cut to one with LIMIT 1",
    "level": "Wrong level of aggregation: per item instead of per order, per order instead of per customer",
    "first-last": "First or latest by date: took the lowest/highest ID, or any order, instead",
    "arithmetic": "Arithmetic: whole-number division, no rounding, or the wrong denominator",
    "sets": "Set logic: 'both', 'never' or 'but not' built wrong",
    "meaning": "A real value with the wrong meaning ('pending' for 'on their way')",
    "sql-error": "SQL error that the retries didn't fix",
    "invented": "Invented a condition or formula the question doesn't ask for",
}

LABELS = {
    "t11": ("ties", "listed all 169 reviewers, sorted"),
    "t13": ("arithmetic", "right percentage, not rounded"),
    "t14": ("sets", "'both years' reduced to 'ordered in 2024'"),
    "t17": ("level", "averaged units per item, not per order"),
    "t18": ("first-last", "lowest order ID instead of earliest date"),
    "t22": ("meaning", "'on their way' became 'pending', not 'shipped'"),
    "n06": ("meaning", "'not sent out yet' became every status but four, so 'shipped'"),
    "n08": ("level", "one count per order (59 rows), not a count of orders"),
    "n12": ("sets", "used order dates for 'signed up in 2024'"),
    "n13": ("level", "averaged item quantities, not lines per order"),
    "n17": ("ties", "listed every category, sorted"),
    "n18": ("level", "customers with the fewest orders, then grouped by country"),
    "n19": ("ties", "listed every city, sorted"),
    "n21": ("sets", "2 of 3 runs: one product instead of those ordered in both Januaries"),
    "n24": ("arithmetic", "SUM / COUNT on whole numbers: decimals lost"),
    "n25": ("level", "grouped by customer, ignoring 'within one calendar month'"),
    "n26": ("first-last", "highest returned order ID instead of the latest order"),
    "n27": ("sql-error", "PostgreSQL cast (::numeric), and every order instead of the first"),
    "n28": ("arithmetic", "counted items, not orders, and didn't round"),
    "n30": ("level", "every year-category pair instead of the top category per year"),
    "m13": ("sql-error", "MAX(COUNT(...)) without a subquery"),
    "m16": ("arithmetic", "percentage divided by 100 again"),
    "m17": ("ties", "top count instead of second-highest, and without the 5-star filter"),
    "m19": ("ties", "LIMIT 1 where 4 customers tie"),
    "m21": ("sets", "guessed category IDs (3, 8) instead of joining on the names"),
    "m23": ("level", "average rating divided by the number of products"),
    "m24": ("level", "grouped per order instead of per customer: no rows"),
    "m25": ("level", "2 of 3 runs: ignored 'in one calendar year'"),
    "m26": ("level", "AVG(order_id) / COUNT(...) instead of orders per customer"),
    "m27": ("level", "1 of 3 runs: the corrected query hit 'ambiguous column' twice"),
    "m28": ("first-last", "HAVING MIN(date) = date instead of each customer's first order"),
    "m29": ("sql-error", "PostgreSQL cast (::numeric) that 2 retries didn't fix"),
    "m30": ("arithmetic", "share of 5-star reviews instead of share of products"),
    "c10": ("meaning", "'electronic dance music' became a media type, not the genre 'Electronica/Dance'"),
    "c12": ("invented", "added WHERE ReportsTo IS NULL, leaving one employee"),
    "c14": ("arithmetic", "share without a composer, among tracks with one, times 100 twice"),
    "c16": ("invented", "MAX(Milliseconds / 30000) instead of counting tracks per album"),
    "c17": ("level", "GROUP BY artist HAVING COUNT(*) = 0 on Album: no rows; the retry didn't fix it"),
    "c18": ("sql-error", "1 of 3 runs: the corrected ranking query hit 'ambiguous column name'"),
    "c19": ("sql-error", "1 of 3 runs: used i.Total outside the subquery that defines it"),
    "c21": ("sets", "'both Rock and Jazz' not enforced (32 rows); the retry didn't fix it"),
    "c22": ("sets", "listed artists with no albums instead of albums never sold"),
    "c23": ("level", "averaged quantity per invoice line, not tracks per invoice"),
    "c25": ("sql-error", "looked for Milliseconds on Album instead of Track, through both retries"),
    "c26": ("sql-error", "looked for Email on Invoice, through both retries"),
    "c29": ("first-last", "1 of 3 runs: highest invoice ID per customer instead of the latest date"),
    "c30": ("arithmetic", "SUM(...) * 100 / COUNT(*) on whole numbers: decimals lost"),
}


def misses() -> dict[str, list[str]]:
    """{split: ids not right in every run} for the held-out runs."""
    result = {}
    for split, name in RUNS.items():
        records = [json.loads(line) for line in (RESULTS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        result[split] = [r["id"] for r in records if float(r["correct"]) < 1]
    return result


def table() -> str:
    found = misses()
    splits = list(RUNS)
    lines = ["| Main cause | " + " | ".join(splits) + " | All | Examples |",
             "|---|" + "---|" * (len(splits) + 2)]
    counts = {cause: {s: sum(LABELS[i][0] == cause for i in found[s]) for s in splits} for cause in CAUSES}
    for cause in sorted(CAUSES, key=lambda c: -sum(counts[c].values())):
        ids = [i for s in splits for i in found[s] if LABELS[i][0] == cause]
        examples = "; ".join(f"{i}: {LABELS[i][1]}" for i in ids[:2])
        lines.append(f"| {CAUSES[cause]} | " + " | ".join(str(counts[cause][s]) for s in splits)
                     + f" | **{len(ids)}** | {examples} |")
    totals = [len(found[s]) for s in splits]
    lines.append("| **All misses** | " + " | ".join(str(t) for t in totals) + f" | **{sum(totals)}** | |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
