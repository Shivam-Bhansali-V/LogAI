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
    human: str = "web"            # web (you decide in the UI) | commander (Commander decides) | reject-once | approve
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
        if req.human == "commander":
            from logpulse.cyclic.agents.commander import gate_decision

            return gate_decision(payload)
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
                    item = json.loads(s.read_text(encoding="utf-8"))
                    item.setdefault("dataset_id", item.get("run_id", "").rsplit("-", 2)[0])
                    items.append(item)
                except json.JSONDecodeError:
                    continue
    return {"runs": items[:100]}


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


# ---------------------------------------------------------------- accuracy comparison (OpenStack)
COMPARE_DIR = PROJECT_ROOT / "output" / "compare"
_COMPARE: Dict[str, Any] = {"status": "idle", "error": ""}


@router.get("/compare")
def compare_result():
    """Latest linear-vs-cyclic accuracy and orchestration-quality report (labels read offline only)."""
    f = COMPARE_DIR / "openstack_comparison.json"
    data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return {"status": _COMPARE["status"], "error": _COMPARE["error"], "result": data}


@router.post("/compare")
def compare_run():
    """Re-score: the linear run (re-used if present) against the latest LLM and offline cyclic runs."""
    if _COMPARE["status"] == "running":
        return {"ok": False, "status": "running"}
    _COMPARE.update(status="running", error="")

    def work() -> None:
        import sys

        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        try:
            import compare_openstack as cmp  # scripts/compare_openstack.py

            if not (cmp.LINEAR_DIR / "verified.json").exists():
                with _RUN_LOCK:
                    cmp.run_linear()
            from logpulse.evaluation.compare import compare

            compare(cmp.LINEAR_DIR, cmp.latest_cyclic(2), cmp.LABELS, COMPARE_DIR)
            _COMPARE["status"] = "done"
        except Exception as exc:  # report, do not crash the API
            _COMPARE.update(status="failed", error=f"{type(exc).__name__}: {exc}")

    threading.Thread(target=work, daemon=True).start()
    return {"ok": True, "status": "running"}


# ---------------------------------------------------------------- live narration + Advisor Q&A (streamed)
from fastapi.responses import StreamingResponse  # noqa: E402

from logpulse.cyclic import narrator  # noqa: E402


class NarrateRequest(BaseModel):
    job_id: str = ""
    run_id: str = ""
    from_step: int = 0
    to_step: int = 10_000


class AskRequest(BaseModel):
    question: str
    job_id: str = ""
    run_id: str = ""
    history: List[Dict[str, str]] = []


def _case_of(run_id: str) -> Optional[Dict[str, Any]]:
    if not run_id:
        return None
    d = (RUNS_DIR / run_id).resolve()
    if d.parent != RUNS_DIR.resolve() or not (d / "case_file.json").exists():
        return None
    return json.loads((d / "case_file.json").read_text(encoding="utf-8"))


def _steps_of(req_job: str, run_id: str) -> tuple[list, Optional[dict], str]:
    with _LOCK:
        job = _JOBS.get(req_job) if req_job else None
        if job:
            return list(job["steps"]), job.get("pending_approval"), job["run_id"]
    case = _case_of(run_id)
    return ([t for t in case.get("trace", [])] if case else []), None, run_id


NDJSON = "application/x-ndjson"


@router.post("/narrate")
def narrate(req: NarrateRequest):
    """Stream a commentary on router steps [from_step, to_step): why each agent ran and what happened.
    Uses the LLM (tokens) only because the page asked; the page calls this only while live narration is on."""
    steps, _, _ = _steps_of(req.job_id, req.run_id)
    batch = [s for s in steps if req.from_step <= int(s.get("step", 0)) < req.to_step]
    return StreamingResponse(narrator.narrate(batch), media_type=NDJSON)


@router.post("/ask")
def ask(req: AskRequest):
    """Ask the Advisor about a live (job_id) or finished (run_id) run; answer is streamed, then verified."""
    if not req.question.strip():
        raise HTTPException(400, "empty question")
    steps, pending, run_id = _steps_of(req.job_id, req.run_id)
    case = None if (req.job_id and req.job_id in _JOBS and _JOBS[req.job_id]["status"] != "completed") else _case_of(run_id)
    record = narrator.run_record(case, steps, pending)
    return StreamingResponse(narrator.ask(req.question, record, req.history), media_type=NDJSON)
