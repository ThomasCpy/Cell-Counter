"""Hours per acquisition from detected times, time zero and manual values"""

from __future__ import annotations

import datetime as dt


def _parse(text: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(text) if text else None
    except ValueError:
        return None


def resolve(acquisitions: list[dict], timing: dict | None) -> dict:
    """timing = {"zero": ISO text or "", "rows": {id: {"hours": number or None, "include": bool}}}"""
    timing = timing or {}
    given = timing.get("rows") or {}
    user_zero = _parse(timing.get("zero") or "")
    included = [a for a in acquisitions if (given.get(a["id"]) or {}).get("include", True)]
    detected = [_parse(a["detected"]) for a in included if a["detected"]]
    detected = [d for d in detected if d]
    zero = user_zero or (min(detected) if detected else None)

    rows = []
    for a in acquisitions:
        entry = given.get(a["id"]) or {}
        include = bool(entry.get("include", True))
        manual = entry.get("hours")
        when = _parse(a["detected"])
        if isinstance(manual, (int, float)):
            hours, source = float(manual), "manual"
        elif when and zero:
            hours, source = round((when - zero).total_seconds() / 3600.0, 2), "detected"
        else:
            hours, source = None, ""
        rows.append({**a, "include": include, "hours": hours, "hours_source": source})

    chosen = [r for r in rows if r["include"]]
    if len(chosen) == 1 and chosen[0]["hours"] is None:
        chosen[0]["hours"], chosen[0]["hours_source"] = 0.0, "single"
    return {
        "zero": zero.isoformat(timespec="seconds") if zero else "",
        "zero_source": "user" if user_zero else ("first" if zero else ""),
        "rows": rows,
        "included": len(chosen),
        "missing": sum(1 for r in chosen if r["hours"] is None),
    }


def labels(rows: list[dict]) -> dict[str, str]:
    """Column label per acquisition: hours, plus run and t when hours repeat"""
    chosen = [r for r in rows if r["include"]]
    counts: dict[float, int] = {}
    for r in chosen:
        counts[r["hours"]] = counts.get(r["hours"], 0) + 1
    out = {}
    for r in chosen:
        base = f"{r['hours']:g} h"
        out[r["id"]] = base if counts[r["hours"]] == 1 else f"{base}, {r['prefix']} t{r['t']}"
    return out
