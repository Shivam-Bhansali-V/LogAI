"""API for the cyclic multi-agent orchestration: start runs, follow router steps live,
approve or reject at the human gate from the browser, and read finished runs."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from logpulse.config import PROJECT_ROOT, load_datasets_registry
from logpulse.cyclic.casefile import Budget
from logpulse.cyclic.llm import disable_llm

router = APIRouter(prefix="/api/cyclic", tags=["cyclic orchestration"])
RUNS_DIR = PROJECT_ROOT / "output" / "cyclic"

_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_RUN_LOCK = threading.Lock()  # one cyclic run at a time (the LLM switch is process-wide)
APPROVAL_TIMEOUT_S = 1800


class CyclicRunRequest(BaseModel):
    dataset_id: str = "openstack_abnormal"
    replay: List[float] = [0.6, 0.8, 1.0]
    human: str = "web"            # web (you decide in the UI) | reject-once | approve
    use_llm: bool = True
    max_rounds: int = 80
    time_budget_s: float = 420.0


class ApprovalRequest(BaseModel):
    job_id: str
    decision: str                 # approve | reject
    note: str = ""


def _public(job: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in job.items() if not k.startswith("_")}


@router.get("/options")
def options():
    reg = load_datasets_registry()
    ds = [{"id": k, "name": v.get("name", k), "available": (PROJECT_ROOT / v["path"]).exists()}
          for k, v in reg.items() if v.get("adapter") == "openstack" or k in ("hdfs_2k", "bgl_2k")]
    return {"datasets": ds, "llm_available": bool(__import__("os").getenv("GROQ_API_KEY")),
            "model": __import__("os").getenv("GROQ_MODEL", "openai/gpt-oss-120b")}


@router.post("/run")
def start_run(req: CyclicRunRequest):
    if _RUN_LOCK.locked():
        raise HTTPException(409, "A cyclic run is already in progress")
    job_id = uuid.uuid4().hex[:8]
    run_id = f"{req.dataset_id}-{time.strftime('%Y%m%d-%H%M%S')}"
    job = {"job_id": job_id, "run_id": run_id, "dataset_id": req.dataset_id, "status": "running", "steps": [],
           "pending_approval": None, "error": "", "started_at": time.time(), "settings": req.model_dump(),
           "_event": threading.Event(), "_decision": None}
    with _LOCK:
        _JOBS[job_id] = job

    def step_cb(step: dict) -> None:
        with _LOCK:
            if step.get("agent") == "human" and step.get("step") == -1:
                job["pending_approval"] = step.get("detail")
            else:
                job["steps"].append(step)

    def human_fn(payload: dict) -> dict:
        if req.human == "approve":
            return {"decision": "approve", "note": "auto-approved (policy)"}
        if req.human == "reject-once":
            if payload.get("rejections_so_far", 0) == 0:
                return {"decision": "reject", "note": f"Restarting {payload.get('root_cause')} did not help in staging; find another cause"}
            return {"decision": "approve", "note": "auto-approved after one rejection (policy)"}
        with _LOCK:
            job["status"] = "awaiting_approval"
            job["_event"].clear()
        if not job["_event"].wait(APPROVAL_TIMEOUT_S):
            decision = {"decision": "approve", "note": "no operator answer within 30 min; approved by timeout"}
        else:
            decision = job["_decision"]
        with _LOCK:
            job["status"] = "running"
            job["pending_approval"] = None
        return decision

    def worker() -> None:
        from logpulse.cyclic.graph import run_case

        with _RUN_LOCK:
            disable_llm(not req.use_llm)
            try:
                budget = Budget(max_rounds=req.max_rounds, time_budget_s=req.time_budget_s)
                case = run_case(req.dataset_id, "", req.replay, "web", budget, None, progress=None,
                                human_fn=human_fn, step_cb=step_cb, run_id=run_id)
                with _LOCK:
                    job["status"] = "completed"
                    job["run_id"] = case.run_id
            except Exception as exc:  # surfaced to the UI
                with _LOCK:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                disable_llm(False)

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "job_id": job_id, "run_id": run_id}


@router.get("/status")
def status(job_id: str, since: int = 0):
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(404, f"job {job_id} not found")
        out = _public(job)
        out["steps"] = job["steps"][since:]
        out["n_steps"] = len(job["steps"])
        out["elapsed"] = round(time.time() - job["started_at"], 1)
        return out


@router.post("/approve")
def approve(req: ApprovalRequest):
    with _LOCK:
        job = _JOBS.get(req.job_id)
        if not job or job["status"] != "awaiting_approval":
            raise HTTPException(409, "no approval pending for this job")
        job["_decision"] = {"decision": req.decision, "note": req.note}
        job["_event"].set()
    return {"ok": True}


@router.get("/runs")
def runs():
    items = []
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            s = d / "summary.json"
            if s.exists():
                try:
                    items.append(json.loads(s.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    continue
    return {"runs": items[:30]}


@router.get("/run/{run_id}")
def run_detail(run_id: str):
    d = (RUNS_DIR / run_id).resolve()
    if d.parent != RUNS_DIR.resolve() or not (d / "case_file.json").exists():
        raise HTTPException(404, f"run {run_id} not found")
    case = json.loads((d / "case_file.json").read_text(encoding="utf-8"))
    for c in case.get("claims", {}).values():  # keep the payload light
        c.get("data", {}).pop("templates", None)
    return {
        "case": case,
        "summary": json.loads((d / "summary.json").read_text(encoding="utf-8")),
        "evaluation": json.loads((d / "evaluation.json").read_text(encoding="utf-8")) if (d / "evaluation.json").exists() else {},
        "report_md": (d / "incident_report.md").read_text(encoding="utf-8") if (d / "incident_report.md").exists() else "",
        "mermaid": (d / "graph.mmd").read_text(encoding="utf-8") if (d / "graph.mmd").exists() else "",
    }
