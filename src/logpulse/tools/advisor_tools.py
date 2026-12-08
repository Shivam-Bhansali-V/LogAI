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
            "description": "Return ranked root-cause candidates with evidence line ids, and the learned 'precedes' graph (lift, support).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_prediction",
            "description": "Return the High/Medium/Low risk score (a score, not a probability), its drivers, time-to-failure band and per-service risk.",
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
            "name": "get_precursors",
            "description": "Return precursor templates that tend to appear before incidents (lift, corrected p-value, lead time).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_signals",
            "description": "Return the strongest label-free detection signals (error_rate, rare_template, template_mix, param_outlier, volume) with evidence line ids.",
            "parameters": {
                "type": "object",
                "properties": {
                    "signal": {"type": "string", "description": "Optional signal name filter."},
                    "limit": {"type": "integer", "description": "Max rows (default 10)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lines",
            "description": "Return log records by line id (cite them as L<id>).",
            "parameters": {
                "type": "object",
                "properties": {"line_ids": {"type": "array", "items": {"type": "integer"}, "description": "Up to 20 line ids."}},
                "required": ["line_ids"],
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
    """Return a dispatcher binding the Advisor tools to EvidenceStore."""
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
            graph = store.load_json("evidence_graph", {})
            return {"method": corr.get("method"), "root_causes": corr.get("root_causes", [])[:5],
                    "precedes_edges": graph.get("edges", [])[:15], "graph_stats": corr.get("graph_stats", {})}
        if name == "get_precursors":
            return store.load_json("precursors", {"precursors": [], "note": "not available in this run"})
        if name == "get_signals":
            return {"signals": store.get_signals(args.get("signal"), limit=int(args.get("limit", 10)))}
        if name == "get_lines":
            return {"lines": store.get_lines(list(args.get("line_ids", [])))}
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
