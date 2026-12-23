"""Charts: does a result have a shape worth drawing, and if so, how?

A chart is drawn only when there is one clear way to read the result: one label per row and one number. A guess would be
worse than none, so everything else stays a table: a single number, two measures, two groupings, missing values, rows cut
off. No model is asked. The rules look only at the columns and the values.

- Years, months or days without a gap become a line, in order of time.
- Other labels become horizontal bars, in the order the query gave.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

MIN_ROWS = 3
MAX_BARS = 30
MAX_POINTS = 400
COLOR = "#0f766e"  # the app's teal (.streamlit/config.toml)

_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_ROUND = re.compile(r"ROUND\((.*?)(,\s*\d+)?\)", re.IGNORECASE)
_AGGREGATE = re.compile(r"(COUNT|SUM|AVG|MIN|MAX)\(\s*(DISTINCT\s+)?([\w.]+|\*)\s*\)", re.IGNORECASE)
_SPOKEN = {"sum": "Total", "avg": "Average", "min": "Lowest", "max": "Highest"}
_NOT_A_MEASURE = {"id", "ids", "code", "zip", "postcode", "phone", "latitude", "longitude"}
_TIMES = [(re.compile(r"(\d{4})"), "year"), (re.compile(r"(\d{4})-(0[1-9]|1[0-2])"), "month"),
          (re.compile(r"(\d{4})-(\d\d)-(\d\d)(?:[ T]00:00(?::00)?)?"), "day")]


@dataclass
class Chart:
    kind: str           # "line" or "bar"
    labels: list[str]
    values: list[float]
    label_title: str
    value_title: str


def pick_chart(columns: list[str], rows: list[tuple], truncated: bool = False) -> Chart | None:
    """The chart for a result, or None if it's better left as a table."""
    if truncated or not MIN_ROWS <= len(rows) <= MAX_POINTS or any(v is None for row in rows for v in row):
        return None
    data = {i: [row[i] for row in rows] for i in range(len(columns))}
    words = {i: {w.lower() for w in _WORDS.findall(name)} for i, name in enumerate(columns)}
    keys = [i for i in data if words[i] & _NOT_A_MEASURE and not _is_calculation(columns[i])]
    times = [i for i in data if i not in keys and _time_steps(data[i], words[i])]
    measures = [i for i in data if i not in keys + times and _is_numeric(data[i])]
    names = [i for i in data if i not in keys + times + measures]
    if len(measures) != 1:
        return None
    values = data[measures[0]]
    if len(set(values)) == 1:
        return None  # bars of equal length say nothing

    if len(times) == 1 and not names and not keys:
        i = times[0]
        steps = _time_steps(data[i], words[i])
        order = sorted(range(len(rows)), key=steps.__getitem__)
        if [steps[n] for n in order] == list(range(min(steps), min(steps) + len(rows))):
            return Chart("line", [_text(data[i][n]) for n in order], [values[n] for n in order],
                         readable(columns[i]), readable(columns[measures[0]]))
        label_columns = times
    elif times:
        return None
    elif len(names) == 2 and [words[i] & {"first", "last"} for i in names] in ([{"first"}, {"last"}], [{"last"}, {"first"}]):
        label_columns = sorted(names, key=lambda i: "last" in words[i])
    elif len(names) == 1:
        label_columns = names
    elif not names and len(keys) == 1:
        label_columns = keys
    else:
        return None

    if len(rows) > MAX_BARS:
        return None
    labels = [" ".join(_text(data[i][n]) for i in label_columns) for n in range(len(rows))]
    if len(set(labels)) < len(labels) and len(keys) == 1 and names:  # two customers with the same name: tell them apart
        labels = [f"{label} ({_text(key)})" for label, key in zip(labels, data[keys[0]])]
    if len(set(labels)) < len(labels):
        return None  # rows with the same label would be drawn as one bar
    return Chart("bar", labels, values, " and ".join(readable(columns[i]) for i in label_columns), readable(columns[measures[0]]))


def vega_spec(chart: Chart) -> dict:
    """The chart in Vega-Lite, for data with the columns "label" and "value"."""
    whole = all(float(v).is_integer() for v in chart.values)
    label = {"field": "label", "type": "ordinal", "sort": None}
    value = {"field": "value", "type": "quantitative", "title": chart.value_title, "scale": {"zero": True, "nice": True},
             "axis": {"tickCount": 5} | ({"tickMinStep": 1} if whole else {})}
    tooltip = [{"field": "label", "type": "nominal", "title": chart.label_title},
               {"field": "value", "type": "quantitative", "title": chart.value_title, "format": "," if whole else ",.2f"}]
    if chart.kind == "line":
        return {
            "height": 300,
            "encoding": {"x": label | {"title": chart.label_title, "axis": {"labelAngle": 0, "labelOverlap": True}}},
            "layer": [
                {"mark": {"type": "line", "color": COLOR, "strokeWidth": 2}, "encoding": {"y": value}},
                # Points show on hover, so the target is a whole column of the chart and not a 2-pixel line
                {"mark": {"type": "point", "color": COLOR, "filled": True, "size": 70},
                 "params": [{"name": "near", "select": {"type": "point", "on": "pointerover", "nearest": True,
                                                        "encodings": ["x"], "clear": "pointerout"}}],
                 "encoding": {"y": value, "tooltip": tooltip,
                              "opacity": {"condition": {"param": "near", "empty": False, "value": 1},
                                          "value": 1 if len(chart.labels) <= 31 else 0}}},
            ]}
    return {
        "height": {"step": 28},
        "mark": {"type": "bar", "color": COLOR, "cornerRadiusEnd": 4, "size": 20},
        "encoding": {"y": label | {"title": None, "axis": {"labelLimit": 200}}, "x": value, "tooltip": tooltip}}


def readable(column: str) -> str:
    """A title for a column of the result: "order_count" becomes "Order count", "AVG(p.price)" "Average price".
    What it can't read, such as a longer calculation, stays as it is."""
    rounded = _ROUND.fullmatch(column.strip())
    name = rounded.group(1) if rounded else column.strip()
    found = _AGGREGATE.fullmatch(name)
    if found:
        function, _, inside = found.groups()
        return "Count" if function.lower() == "count" else f"{_SPOKEN[function.lower()]} {_words(inside.split('.')[-1])}"
    if len(name) < 3 or not name.isidentifier():
        return column
    spoken = _words(name)
    return spoken[0].upper() + spoken[1:]


def _words(name: str) -> str:
    return " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in _WORDS.findall(name)) or name


def _is_calculation(column: str) -> bool:
    """COUNT(customer_id) and num_ids are numbers to compare, not IDs."""
    return "(" in column or bool(re.match(r"(num|number|count|total|n)_", column, re.IGNORECASE))


def _is_numeric(values: list) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) != float("inf") for v in values)


def _time_steps(values: list, words: set[str]) -> list[int] | None:
    """Each value as a number of years, months or days, so that neighbours differ by 1. None if they aren't times."""
    if "month" in words and "year" not in words:
        months = [int(v) if re.fullmatch(r"\d{1,2}", str(v)) else 0 for v in values]
        if all(1 <= m <= 12 for m in months):
            return months
    if "week" in words:
        return None  # "2024-05" may be week 5
    for pattern, unit in _TIMES:
        found = [pattern.fullmatch(str(v)) for v in values]
        if not all(found):
            continue
        parts = [[int(p) for p in m.groups()] for m in found]
        if unit == "year":
            # 2024 is a year in a column called year, or as text from strftime('%Y'), but may also be an amount
            named = "year" in words or "yr" in words or all(isinstance(v, str) for v in values)
            return [p[0] for p in parts] if named and all(1000 <= p[0] <= 2200 for p in parts) else None
        if unit == "month":
            return [p[0] * 12 + p[1] for p in parts]
        try:
            return [date(*p).toordinal() for p in parts]
        except ValueError:
            return None
    return None


def _text(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value).strip() or "(empty)"
