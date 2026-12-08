"""Shared column constants, Finding dataclass, and LangGraph Pydantic state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from pydantic import BaseModel, Field

COL_LABEL = "label"
COL_IS_ALERT = "is_alert"
COL_TIMESTAMP = "timestamp"
COL_NODE = "node"
COL_RACK = "rack"
COL_MIDPLANE = "midplane"
COL_COMPONENT = "component"
COL_LEVEL = "level"
COL_TRACE_ID = "trace_id"
COL_ERROR_CODE = "error_code"
COL_CONTENT = "content"

COL_LINE_ID = "line_id"  # stable record id, cited as evidence ("L123")
COL_ENTITY = "entity"  # "vm:<uuid>", "block:blk_..", "location:R02-M1", "ip:..", "host:.." or ""
COL_PARAMS = "params"  # numbers of the record in template order, "|"-joined
COL_SOURCE_FILE = "source_file"

COL_CLEAN = "clean_content"
COL_TEMPLATE_ID = "template_id"
COL_EVENT_ID = "event_id"

SEVERE_LEVELS = ["ERROR", "FATAL", "SEVERE", "FAILURE", "CRITICAL", "ALERT", "EMERG"]

CONFIRMED = "confirmed"
DOWNGRADED = "downgraded"
REJECTED = "rejected"


@dataclass
class Finding:
    """One anomaly candidate flagged by Doctor and verified by Skeptic."""

    window_start: str
    window_end: str
    scope: str
    score: float
    detectors: List[str]
    reasons: List[str]
    evidence: List[str] = field(default_factory=list)
    verdict: str = ""
    skeptic_notes: List[str] = field(default_factory=list)
    peak_window: str = ""
    type: str = ""
    signals: List[Dict[str, Any]] = field(default_factory=list)
    evidence_line_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class AgentStepTrace(BaseModel):
    agent: str
    status: str = "completed"
    seconds: float = 0.0
    summary: Dict[str, Any] = Field(default_factory=dict)


class LogPulseState(BaseModel):
    """Shared Pydantic state passed across the 5-agent LangGraph StateGraph."""

    dataset_id: str = "bgl_2k"
    raw_path: str = ""
    adapter_name: str = "auto"
    window_minutes: int = 5
    use_cache: bool = False
    processed_dir: str = ""

    ingestion_summary: Dict[str, Any] = Field(default_factory=dict)
    eda_summary: Dict[str, Any] = Field(default_factory=dict)

    anomaly_summary: Dict[str, Any] = Field(default_factory=dict)
    confirmed_count: int = 0
    downgraded_count: int = 0
    rejected_count: int = 0
    has_anomalies: bool = False
    validation_summary: Dict[str, Any] = Field(default_factory=dict)

    correlation_summary: Dict[str, Any] = Field(default_factory=dict)
    root_causes: List[Dict[str, Any]] = Field(default_factory=list)

    prediction_summary: Dict[str, Any] = Field(default_factory=dict)
    risk_level: str = "Low"
    risk_score: float = 0.0
    urgent_flag: bool = False

    recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    advisor_summary: str = ""

    errors: List[str] = Field(default_factory=list)
    agent_trace: List[AgentStepTrace] = Field(default_factory=list)
