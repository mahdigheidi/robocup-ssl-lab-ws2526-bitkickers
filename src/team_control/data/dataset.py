"""Read recorded sessions (see recorder.py for the row layout).

    python -m team_control.data.dataset learning_data/session_*.jsonl

prints, per file, how many ticks were recorded, the tick rate, and for each
robot the share of ticks that have a command (should be close to 100%).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path


def read_rows(path: str | Path) -> Iterator[dict]:
    """Yield one row dict per line; skips a truncated last line."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                break  # recorder was killed mid-line


def to_dataframe(path: str | Path):
    """Rows as a pandas DataFrame with columns frame_id, world_state, commands."""
    import pandas as pd  # optional dependency

    return pd.DataFrame(list(read_rows(path)), columns=["frame_id", "world_state", "commands"])


def summarize(path: str | Path) -> str:
    rows = list(read_rows(path))
    if not rows:
        return f"{path}: no rows"
    seen: Counter[str] = Counter()
    commanded: Counter[str] = Counter()
    events: Counter[str] = Counter()
    for row in rows:
        ws, cmds = row["world_state"], row["commands"]
        for team in ("yellow", "blue"):
            for rid in ws[team]:
                seen[f"{team} {rid}"] += 1
                commanded[f"{team} {rid}"] += rid in cmds[team]
        events.update(ws["events"])
    duration = rows[-1]["world_state"]["t"] - rows[0]["world_state"]["t"]
    lines = [
        f"{path}: {len(rows)} ticks over {duration:.1f} s ({len(rows) / duration:.1f} Hz)"
        if duration > 0
        else f"{path}: {len(rows)} ticks",
        f"  frames {rows[0]['frame_id']} .. {rows[-1]['frame_id']}",
        "  command coverage: "
        + ", ".join(
            f"{k} {100 * commanded[k] / seen[k]:.0f}%" for k in sorted(seen) if commanded[k]
        ),
    ]
    uncontrolled = sorted(k for k in seen if not commanded[k])
    if uncontrolled:
        lines.append("  seen but never commanded: " + ", ".join(uncontrolled))
    if events:
        lines.append("  events: " + ", ".join(f"{k} x{v}" for k, v in sorted(events.items())))
    return "\n".join(lines)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(summarize(p))
