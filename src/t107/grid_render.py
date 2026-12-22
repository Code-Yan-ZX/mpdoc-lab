"""Serialize a list of table dicts ({grid_con, original_markup}) for prompts."""
from __future__ import annotations

import sys
sys.path.insert(0, ".")

from src.t107.s1_binding_benchmark import column_paths, header_rows


def render_grid_list(grids, max_chars=30000, cell_chars=80):
    blocks = []
    for ti, table in enumerate(grids, 1):
        grid = table.get("grid_con") or []
        if not grid:
            continue
        hrows = header_rows(grid)
        ncols = max((len(row) for row in grid), default=0)
        paths = column_paths(grid, hrows, ncols)
        lines = [f"Table {ti} (columns: " + " | ".join(
            f"c{c}={paths[c]}" for c in range(ncols)) + ")"]
        for r in range(max(hrows) + 1, len(grid)):
            row = grid[r]
            cells = " | ".join(
                f"c{c}={str(row[c])[:cell_chars] if c < len(row) else ''}"
                for c in range(min(len(row), ncols)))
            lines.append(f"r{r}: {cells}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)[:max_chars]