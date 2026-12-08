"""Structured read-only tools for Agent 5 (Advisor). Never dumps raw logs wholesale."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from logpulse.correlation.evidence_store import EvidenceStore

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_error_summary",
            "description": "Get error counts, severe rate, and top error codes, optionally filtered by service or time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Optional service or component name filter."},
                    "window": {"type": "string", "description": "Optional ISO window timestamp filter."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_templates",
            "description": "Return top recurring log event templates and counts, optionally inside one time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "window": {"type": "string", "description": "Optional ISO window timestamp."},
                    "limit": {"type": "integer", "description": "Max templates to return (default 8)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_anomalies",
            "description": "Return verified anomalies with reasons, severity score, scope, and evidence snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max anomalies to return (default 8)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_timeline",
            "description": "Return correlated severe/warning event timeline across services.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max timeline entries (default 20)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_root_cause",
            "description": "Return ranked candidate root-cause services, earliest onset, and dependency links.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_prediction",
            "description": "Return failure prediction risk score, High/Medium/Low badge, SHAP drivers, TTF estimate, and backtest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Optional specific service name to inspect."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_logs",
            "description": "Search parsed logs for a specific keyword and return up to 12 matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "Keyword or error code to search for."},
                },
                "required": ["keyword"],
            },
        },
    },
]


def build_tool_executor(cfg: dict) -> Callable[[str, Dict[str, Any]], Any]:
    """Return a dispatcher binding the 7 Advisor tools to EvidenceStore."""
    store = EvidenceStore(cfg)

    def execute(name: str, args: Dict[str, Any]) -> Any:
        if name == "get_error_summary":
            return store.get_error_summary(service=args.get("service"), window=args.get("window"))
        if name == "top_templates":
            return store.top_templates(window=args.get("window"), limit=int(args.get("limit", 8)))
        if name == "get_anomalies":
            findings = store.load_json("findings", {})
            items = findings.get("top_findings", [])[: int(args.get("limit", 8))]
            return {"pipeline": findings.get("pipeline", {}), "anomalies": items}
        if name == "get_timeline":
            corr = store.load_json("correlation", {})
            return {"incidents": corr.get("incidents", []), "timeline": corr.get("timeline", [])[: int(args.get("limit", 20))]}
        if name == "get_root_cause":
            corr = store.load_json("correlation", {})
            return {"root_causes": corr.get("root_causes", []), "graph_stats": corr.get("graph_stats", {})}
        if name == "get_prediction":
            pred = store.load_json("prediction", {})
            svc = args.get("service")
            if svc:
                matches = [s for s in pred.get("service_risks", []) if svc.lower() in s["service"].lower()]
                return {
                    "overall_risk_level": pred.get("overall_risk_level"),
                    "overall_risk_score": pred.get("overall_risk_score"),
                    "matching_services": matches,
                    "shap_top_features": pred.get("shap_top_features", []),
                }
            return {k: v for k, v in pred.items() if k != "risk_series"}
        if name == "search_logs":
            return {"matches": store.search_logs(str(args.get("keyword", "")), limit=12)}
        return {"error": f"Unknown tool: {name}"}

    return execute
