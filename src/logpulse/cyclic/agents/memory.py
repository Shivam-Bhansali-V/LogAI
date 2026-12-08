"""Memory Agent: remembers approved cases and recalls similar ones, with historical verification.

Cases are stored in data/memory/case_memory.json as the set of masked templates
seen in the incident plus the approved root cause. A recall only counts when
the historical verification guardrail passes (enough template overlap AND the
remembered root cause exists in this log), so a loose similarity match never
pushes a hypothesis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from logpulse.config import PROJECT_ROOT
from logpulse.cyclic import guardrails as G
from logpulse.cyclic.casefile import CaseFile
from logpulse.cyclic.context import RunContext

MEMORY_PATH = PROJECT_ROOT / "data" / "memory" / "case_memory.json"


def _load() -> List[Dict[str, Any]]:
    if not MEMORY_PATH.exists():
        return []
    try:
        return json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def recall(case: CaseFile, ctx: RunContext, templates: List[str]) -> List[Dict[str, Any]]:
    mine = set(templates)
    out = []
    for m in _load():
        if m.get("run_id") == case.run_id:
            continue
        theirs = set(m.get("templates", []))
        if not mine or not theirs:
            continue
        jac = len(mine & theirs) / len(mine | theirs)
        match = {"run_id": m["run_id"], "dataset": m.get("dataset"), "root_cause": m.get("root_cause"),
                 "jaccard": round(jac, 3), "approved": m.get("approved", False)}
        match["verified"] = G.historical_verification(case, match, ctx)
        out.append(match)
    out.sort(key=lambda x: -x["jaccard"])
    case.memory_matches = out[:5]
    return [m for m in out if m["verified"] and m["approved"]][:3]


def remember(case: CaseFile, root_cause: str, templates: List[str], approved: bool, confidence: float) -> None:
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    mem = [m for m in _load() if m.get("run_id") != case.run_id]
    mem.append({"run_id": case.run_id, "dataset": case.dataset_id, "root_cause": root_cause,
                "templates": sorted(set(templates))[:200], "approved": approved, "confidence": confidence})
    MEMORY_PATH.write_text(json.dumps(mem[-200:], indent=2), encoding="utf-8")
