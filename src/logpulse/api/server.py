"""FastAPI server for LogPulse: Swagger /docs, async LangGraph job runner, uploads, and Groq Advisor."""

from __future__ import annotations

import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import pyarrow.parquet as pq
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from logpulse import state as S
from logpulse.agents.advisor_agent import answer_question
from logpulse.config import PROJECT_ROOT, load_config, load_datasets_registry
from logpulse.correlation.evidence_store import EvidenceStore
from logpulse.orchestrator.graph import export_mermaid, run_pipeline
from logpulse.api.cyclic_routes import router as cyclic_router

app = FastAPI(
    title="LogPulse Predictive Incident Intelligence API",
    version="2.0.0",
    description="Multi-Agent LangGraph + Groq Log Analytics & Failure Prediction Backend",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cyclic_router)

# In-memory background job tracker to avoid HTTP proxy timeouts on large datasets.
_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


class RunRequest(BaseModel):
    dataset_id: str = "bgl_2k"
    adapter: str = "auto"


class AdvisorRequest(BaseModel):
    dataset_id: str = "bgl_2k"
    question: str


def _resolve_store(dataset_id: str) -> EvidenceStore:
    cfg = load_config(dataset_id=dataset_id, use_dataset_cache=True)
    cache_dir = Path(cfg["paths"]["processed_dir"])
    if (cache_dir / "eda_summary.json").exists():
        return EvidenceStore(cfg)
    default_cfg = load_config(dataset_id=dataset_id, use_dataset_cache=False)
    if (Path(default_cfg["paths"]["processed_dir"]) / "eda_summary.json").exists():
        return EvidenceStore(default_cfg)
    raise HTTPException(status_code=404, detail=f"No cached pipeline results for '{dataset_id}'. Run pipeline first.")


def _launch_job(dataset_id: str, raw_path: str = "", adapter: str = "auto") -> str:
    job_id = str(uuid.uuid4())[:8]
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "dataset_id": dataset_id,
            "status": "running",
            "current_stage": "queued",
            "completed_stages": [],
            "error": "",
        }

    def _progress(stage: str):
        with _JOBS_LOCK:
            job = _JOBS[job_id]
            prev = job["current_stage"]
            if prev not in ("queued", stage) and prev not in job["completed_stages"]:
                job["completed_stages"].append(prev)
            job["current_stage"] = stage

    def _worker():
        try:
            state = run_pipeline(
                dataset_id=dataset_id,
                raw_path=raw_path,
                adapter_name=adapter,
                save_to_cache=True,
                progress_cb=_progress,
            )
            with _JOBS_LOCK:
                job = _JOBS[job_id]
                if job["current_stage"] not in ("queued",) and job["current_stage"] not in job["completed_stages"]:
                    job["completed_stages"].append(job["current_stage"])
                job["current_stage"] = "completed"
                job["status"] = "completed"
                job["result"] = state.model_dump()
        except Exception as exc:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return job_id


@app.get("/")
def root():
    return {
        "service": "LogPulse Predictive Incident Intelligence API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/api/health",
        "ui": "http://localhost:3000",
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "logpulse-api", "framework": "fastapi"}


@app.get("/api/datasets")
def list_datasets():
    registry = load_datasets_registry()
    base_cfg = load_config()
    cache_root = Path(base_cfg["paths"]["cache_dir"])
    items = []
    for ds_id, meta in registry.items():
        raw_path = PROJECT_ROOT / meta["path"]
        cached = (cache_root / ds_id / "eda_summary.json").exists()
        items.append({
            "id": ds_id,
            "name": meta.get("name", ds_id),
            "adapter": meta.get("adapter", "auto"),
            "description": meta.get("description", ""),
            "labeled": bool(meta.get("labeled", False)),
            "synthetic": bool(meta.get("synthetic", False)),
            "available": raw_path.exists(),
            "cached": cached,
        })
    if cache_root.exists():
        for sub in sorted(cache_root.iterdir()):
            if sub.is_dir() and sub.name not in registry and (sub / "eda_summary.json").exists():
                items.append({
                    "id": sub.name,
                    "name": f"Custom Upload ({sub.name})",
                    "adapter": "auto",
                    "description": "User-uploaded log file analyzed via auto-detect adapter.",
                    "labeled": False,
                    "synthetic": False,
                    "available": True,
                    "cached": True,
                })
    return {"datasets": items, "mermaid": export_mermaid()}


@app.post("/api/pipeline/run")
def trigger_pipeline(req: RunRequest):
    job_id = _launch_job(dataset_id=req.dataset_id, adapter=req.adapter)
    return {"ok": True, "job_id": job_id, "dataset_id": req.dataset_id, "status": "running"}


@app.get("/api/pipeline/status")
def pipeline_status(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return dict(job)


@app.post("/api/upload")
async def upload_log(file: UploadFile = File(...)):
    uploads_dir = PROJECT_ROOT / "data" / "raw" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", file.filename or "uploaded.log")
    dest = uploads_dir / safe_name
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)

    ds_id = "upload_" + re.sub(r"[^a-z0-9_]", "_", Path(safe_name).stem.lower())
    job_id = _launch_job(dataset_id=ds_id, raw_path=str(dest), adapter="auto")
    return {"ok": True, "job_id": job_id, "dataset_id": ds_id, "status": "running"}


@app.get("/api/overview")
def get_overview(dataset: str = "bgl_2k"):
    store = _resolve_store(dataset)
    eda = store.load_json("eda_summary", {})
    findings = store.load_json("findings", {})
    validation = store.load_json("validation", {})
    prediction = store.load_json("prediction", {})
    recommendations = store.load_json("recommendations", {})
    orch = store.load_json("orchestrator_state", {})
    templates = store.load_json("templates", {})

    return {
        "dataset_id": dataset,
        "eda": eda,
        "pipeline": findings.get("pipeline", {}),
        "validation": validation,
        "overall_risk_level": prediction.get("overall_risk_level", "Low"),
        "overall_risk_score": prediction.get("overall_risk_score", 0.0),
        "service_risks": prediction.get("service_risks", []),
        "recommendations": recommendations.get("recommendations", []),
        "executive_summary": recommendations.get("executive_summary", ""),
        "agent_trace": orch.get("agent_trace", []),
        "top_templates": templates.get("events", [])[:12],
        "affected_scopes": findings.get("affected_scopes", []),
        "early_signals": findings.get("early_signals", {}),
    }


@app.get("/api/timeline")
def get_timeline(dataset: str = "bgl_2k", service: Optional[str] = None):
    store = _resolve_store(dataset)
    feat = store.load_features()
    if feat.empty:
        return {"series": [], "services": [], "anomalies": []}

    pred = store.load_json("prediction", {})
    risk_map = {r["window"]: r["risk_score"] for r in pred.get("risk_series", [])}
    verified = store.load_json("verified", {})
    services = ["all"] + [s["service"] for s in pred.get("service_risks", [])[:12]]

    if service and service != "all":
        parsed_path = Path(store.cfg["paths"]["parsed"])
        if parsed_path.exists():
            df = pq.read_table(parsed_path, columns=[S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL]).to_pandas()
            df = df[df[S.COL_COMPONENT].astype(str) == service]
            if not df.empty:
                mins = int(pred.get("window_minutes", 5))
                df["window"] = df[S.COL_TIMESTAMP].dt.floor(f"{mins}min")
                df["is_severe"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)
                df["is_warn"] = df[S.COL_LEVEL] == "WARNING"
                agg = df.groupby("window").agg(
                    n_lines=("is_severe", "size"),
                    n_severe=("is_severe", "sum"),
                    n_warning=("is_warn", "sum"),
                )
                agg["severe_rate"] = agg["n_severe"] / agg["n_lines"].replace(0, 1)
                feat = agg.reset_index()

    step = max(1, len(feat) // 400)
    sampled = feat.iloc[::step]

    series = []
    for _, row in sampled.iterrows():
        w_str = str(row["window"])
        series.append({
            "window": w_str,
            "n_lines": int(row.get("n_lines", 0)),
            "n_severe": int(row.get("n_severe", 0)),
            "n_warning": int(row.get("n_warning", 0)),
            "severe_rate": round(float(row.get("severe_rate", 0.0)), 4),
            "n_new_events": int(row.get("n_new_events", 0)),
            "n_retries_timeouts": int(row.get("n_retries_timeouts", 0)),
            "risk_score": round(float(risk_map.get(w_str, 0.0)), 4),
        })

    return {
        "series": series,
        "services": services,
        "anomalies": [
            {
                "peak_window": f["peak_window"],
                "window_start": f["window_start"],
                "window_end": f["window_end"],
                "scope": f["scope"],
                "score": f["score"],
                "verdict": f["verdict"],
            }
            for f in verified.get("findings", [])
        ],
    }


@app.get("/api/anomalies")
def get_anomalies(dataset: str = "bgl_2k"):
    store = _resolve_store(dataset)
    verified = store.load_json("verified", {})
    findings = store.load_json("findings", {})
    evidence_map = {f["peak_window"]: f for f in findings.get("top_findings", [])}
    items = []
    for f in verified.get("findings", []):
        rich = evidence_map.get(f["peak_window"], {})
        items.append({
            **f,
            "evidence": rich.get("evidence", f.get("evidence", [])),
            "peak_metrics": rich.get("peak_metrics", {}),
        })
    return {"summary": verified.get("summary", {}), "anomalies": items}


@app.get("/api/root-cause")
def get_root_cause(dataset: str = "bgl_2k"):
    store = _resolve_store(dataset)
    corr = store.load_json("correlation", {})
    graph = store.load_json("evidence_graph", {"nodes": [], "edges": []})
    return {**corr, "graph": graph}


@app.get("/api/prediction")
def get_prediction(dataset: str = "bgl_2k"):
    store = _resolve_store(dataset)
    pred = store.load_json("prediction", {})
    recs = store.load_json("recommendations", {})
    return {**pred, "recommendations": recs.get("recommendations", []), "urgent": recs.get("urgent", False)}


@app.post("/api/advisor/ask")
def ask_advisor(req: AdvisorRequest):
    store = _resolve_store(req.dataset_id)
    return answer_question(req.question, cfg=store.cfg)


@app.get("/api/signals")
def get_signals(dataset: str = "bgl_2k", signal: Optional[str] = None, limit: int = 200):
    store = _resolve_store(dataset)
    return {"signals": store.get_signals(signal, limit=limit)}


@app.get("/api/incidents")
def get_incidents(dataset: str = "bgl_2k"):
    corr = _resolve_store(dataset).load_json("correlation", {})
    return {"method": corr.get("method"), "incidents": corr.get("incidents", []), "timeline": corr.get("timeline", [])}


@app.get("/api/graph")
def get_graph(dataset: str = "bgl_2k"):
    return _resolve_store(dataset).load_json("evidence_graph", {"nodes": [], "edges": []})


@app.get("/api/precursors")
def get_precursors(dataset: str = "bgl_2k"):
    return _resolve_store(dataset).load_json("precursors", {"precursors": [], "note": "not available in this run"})


@app.get("/api/verification")
def get_verification(dataset: str = "bgl_2k"):
    return _resolve_store(dataset).load_json("verification", {"note": "not available in this run"})


@app.get("/api/recommendations")
def get_recommendations(dataset: str = "bgl_2k"):
    return _resolve_store(dataset).load_json("recommendations", {})


@app.get("/api/lines")
def get_lines(dataset: str = "bgl_2k", ids: str = ""):
    line_ids = [int(x) for x in re.findall(r"\d+", ids)][:20]
    return {"lines": _resolve_store(dataset).get_lines(line_ids)}
