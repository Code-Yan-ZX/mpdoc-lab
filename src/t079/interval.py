"""Build explicit row-interval questions over unmodified continued tables."""

from itertools import chain


def proposals(tables, column_proposals):
    """Preserve all eligible rows of the same table, including both sides of the interval."""
    for table in tables:
        if not 2 <= len(table.pages) <= 4:
            continue
        if max(table.pages) - min(table.pages) >= 6:
            continue
        rows = list(range(table.first_data, len(table.grid)))
        if not 8 <= len(rows) <= 38:
            continue
        pages = list(range(min(table.pages), max(table.pages) + 1))
        # Prefer roughly half-to-three-quarters of the logical rows, away from table edges.
        starts = [0, 1, max(2, len(rows) // 5), len(rows) // 3]
        lengths = sorted({max(5, len(rows) * n // 10) for n in (5, 6, 7, 8)})
        intervals = {(start, min(start + length, len(rows))) for start in starts for length in lengths}
        intervals |= {(max(0, len(rows) - length), len(rows)) for length in lengths}
        for start, stop in sorted(intervals, key=lambda pair: (abs(pair[1] - pair[0] - len(rows) * 0.65), pair)):
            inside = rows[start:stop]
            outside = list(chain(rows[:start], rows[stop:]))
            if len(outside) < 3:
                continue
            for column, header in enumerate(table.header):
                if not header.strip() or len(header) > 55 or table.header.count(header) != 1:
                    continue
                candidates = [(inside, table, column, True), (outside, table, column, False)]
                yield from column_proposals(table, candidates, header.strip(), pages, None)


def annotate(case):
    """Replace the table-wide scope wording with visible boundary labels."""
    rows = sorted((r for r in case["rows"] if r["in_scope"]), key=lambda r: r["published_row"])
    first = rows[0]["label"]
    last = rows[-1]["label"]
    table = case["table"]
    original = f"How many data rows in {table}"
    if not case["question"].startswith(original):
        raise ValueError("Cannot apply a row interval to a different question template")
    bounded = f'How many data rows in {table}, starting at "{first}" and ending at "{last}" (inclusive),'
    case["question"] = bounded + case["question"][len(original):]
    description = case["scope"]["description"]
    outside = description.find(" The in-scope row centers")
    anchors = description[outside:] if outside >= 0 else ""
    case["scope"]["description"] = f'Use the interval of {table} from "{first}" to "{last}", inclusive.' + anchors
    case["scope_kind"] = "row_interval"
    return case
