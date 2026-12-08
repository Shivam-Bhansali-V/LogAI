"""Agent 2 (Doctor, part 1): label-free detection signals -> one common signal table.

Every detector returns rows with the same schema (docs/CONTRACT.md):

    window_start | signal | score | strength | scope | key | detail

score is detector-native (a robust z or a count); strength maps it to 0..1 so
signals can be compared and fused. strength >= EXTREME means the signal alone
is strong enough for the Skeptic to confirm an episode.

Signals:
  error_rate     robust past-only z of severe/failure lines per window
  rare_template  records whose template was seen fewer than RARE_BELOW times
                 before (online, no look-ahead), after a warm-up
  template_mix   PCA residual (SPE) of the per-window template mix
  param_outlier  numbers far outside their template's normal range (durations,
                 sizes); catches failures that never log an error
  volume         robust z of line volume (spikes and drops)
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from logpulse import state as S
from logpulse.config import load_config
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes

log = get_logger("signals")

SIGNAL_COLUMNS = ["window_start", "signal", "score", "strength", "scope", "key", "detail"]
EXTREME = 0.9
BASELINE_HOURS = 24
RARE_BELOW = 5
MAX_EVIDENCE = 8
PARAM_MIN_LINES = 20
PARAM_Z = 5.0

FAILURE_RE = re.compile(
    r"\b(?:fail(?:ed|ure|ing)?|error|exception|fatal|panic|abort(?:ed)?|timed? ?out|refused|denied|"
    r"unreachable|unavailable|corrupt(?:ed)?|lost|crash(?:ed)?|kill(?:ed)?|segfault|cannot|unable)\b",
    re.IGNORECASE,
)
# numbers that name a category rather than measure something: z-scores on them are meaningless
# (HTTP 404 vs 200 is an error class, which the level/error signals already see)
CATEGORICAL_WORD_RE = re.compile(r"\b(?:status|code|errno|port|pid|uid|gid|version|http)\b[:=/]?\s*$", re.IGNORECASE)
DURATION_WORD_RE = re.compile(
    r"(?:\b(?:took|took:|elapsed|duration|latency|time|seconds?|secs?|ms|msec|millis(?:econds)?|"
    r"minutes?|wait(?:ed)?|delay(?:ed)?|bytes|size|len|length|kb|mb)\b)",
    re.IGNORECASE,
)


ROUTINE_COVERAGE = 0.2  # an event present in >= 20 % of windows is background traffic


def routine_failure_events(df: pd.DataFrame, window: pd.Series) -> set:
    """Events whose failure-sounding TEXT is routine: never logged at a severe level, yet present in
    >= ROUTINE_COVERAGE of windows. OpenStack logs "HTTP exception thrown: No instances found for any
    event" at INFO every ~40 s; the word "exception" made it the 'root cause'. A real failure either
    carries a severe level or is not an all-day background message."""
    if df.empty:
        return set()
    ev = df[S.COL_EVENT_ID]
    text = df[S.COL_CONTENT].astype(str).str.slice(0, 400)
    fail = (df[S.COL_LEVEL] != "DEBUG") & text.str.contains(FAILURE_RE, na=False)
    if not fail.any():
        return set()
    n_win = max(1, int(window.nunique()))
    coverage = window[fail].groupby(ev[fail]).nunique() / n_win
    severe_ev = set(ev[df[S.COL_LEVEL].isin(S.SEVERE_LEVELS)])
    return {int(e) for e, c in coverage.items() if c >= ROUTINE_COVERAGE and e not in severe_ev}


def z_strength(z: float | np.ndarray) -> np.ndarray:
    """z = 3 -> 0.17, z = 8 -> 1.0 (Team-agreed mapping, same as the evaluation docs)."""
    return np.clip((np.asarray(z, dtype=float) - 2.0) / 6.0, 0.0, 1.0)


def baseline_windows(n_windows: int, minutes: int) -> int:
    full = max(4, int(BASELINE_HOURS * 60 / max(1, minutes)))
    if n_windows >= full * 3:
        return full
    return max(3, min(full, n_windows // 5))


def robust_past_z(series: pd.Series, base_n: int, floor: float) -> tuple[pd.Series, pd.Series]:
    """Robust z of each window against the median/MAD of the previous base_n windows only."""
    past = series.shift(1)
    roll = past.rolling(base_n, min_periods=max(2, base_n // 3))
    med = roll.median()
    mad = roll.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    scale = np.maximum(1.4826 * mad, floor)
    return ((series - med) / scale).fillna(0.0), med


def _row(ws, signal, score, strength, scope, key, detail: dict) -> dict:
    return {
        "window_start": ws,
        "signal": signal,
        "score": round(float(score), 3),
        "strength": round(float(strength), 3),
        "scope": str(scope),
        "key": str(key),
        "detail": json.dumps(detail, default=str),
    }


def _top_scope(g: pd.DataFrame) -> str:
    for col in (S.COL_ENTITY, S.COL_COMPONENT):
        vc = g[col].astype(str)
        vc = vc[vc != ""].value_counts()
        if len(vc) and vc.iloc[0] >= 0.5 * len(g):
            return vc.index[0]
    return "system"


def error_rate_signals(df: pd.DataFrame, grid: pd.DatetimeIndex, base_n: int) -> list[dict]:
    bad = df[df["is_bad"]]
    per = df.groupby("window").agg(n=("is_bad", "size"), bad=("is_bad", "sum")).reindex(grid, fill_value=0)
    rate = per["bad"] / per["n"].replace(0, np.nan)
    z_rate, med_rate = robust_past_z(rate.fillna(0.0), base_n, floor=0.02)
    z_cnt, med_cnt = robust_past_z(per["bad"].astype(float), base_n, floor=1.0)
    z = np.maximum(z_rate, z_cnt)
    rows = []
    for ws in grid[(z >= 3.0) & (per["bad"] > 0)]:
        g = bad[bad["window"] == ws]
        rows.append(_row(ws, "error_rate", z[ws], z_strength(z[ws]), _top_scope(g), "ALL", {
            "bad_lines": int(per.at[ws, "bad"]), "lines": int(per.at[ws, "n"]),
            "rate": round(float(rate.get(ws, 0) or 0), 4), "normal_rate": round(float(med_rate.get(ws, 0) or 0), 4),
            "line_ids": g[S.COL_LINE_ID].head(MAX_EVIDENCE).tolist(),
            "why": f"{int(per.at[ws, 'bad'])} error/failure lines ({float(rate.get(ws, 0) or 0):.1%}) vs normal "
                   f"{float(med_rate.get(ws, 0) or 0):.1%} (robust z {z[ws]:.1f})",
        }))
    return rows


def rare_template_signals(df: pd.DataFrame, warmup_end: pd.Timestamp) -> list[dict]:
    seen_before = df.groupby(S.COL_EVENT_ID, observed=True).cumcount()
    rare = df[(seen_before < RARE_BELOW) & (df[S.COL_TIMESTAMP] >= warmup_end)].copy()
    rare["new"] = seen_before[rare.index] == 0
    rows = []
    for ws, g in rare.groupby("window"):
        n_new = int(g["new"].sum())
        new_bad = bool((g["new"] & g["is_bad"]).any())
        strength = min(0.7, 0.25 + 0.1 * np.log1p(len(g)))
        if new_bad:
            strength = EXTREME  # a never-seen-before failure message is strong on its own
        rows.append(_row(ws, "rare_template", len(g), strength, _top_scope(g), "ALL", {
            "rare_lines": int(len(g)), "new_templates": n_new, "new_failure_template": new_bad,
            "events": g[S.COL_EVENT_ID].astype(int).value_counts().head(5).to_dict(),
            "line_ids": g.sort_values("is_bad", ascending=False)[S.COL_LINE_ID].head(MAX_EVIDENCE).tolist(),
            "why": f"{len(g)} records from rare templates ({n_new} never seen before"
                   f"{', incl. a new failure message' if new_bad else ''})",
        }))
    return rows


def _whole_windows(df: pd.DataFrame, grid: pd.DatetimeIndex) -> np.ndarray:
    """False for the log's first and last windows when they are only partly observed: a volume
    drop or an odd message mix there is the file starting or ending, not the system changing."""
    step = grid[1] - grid[0] if len(grid) > 1 else pd.Timedelta(minutes=1)
    first, last = df[S.COL_TIMESTAMP].min(), df[S.COL_TIMESTAMP].max()
    return np.asarray((grid >= first) & (grid + step <= last))


def template_mix_signals(df: pd.DataFrame, grid: pd.DatetimeIndex, base_n: int) -> list[dict]:
    counts = df.groupby(["window", S.COL_EVENT_ID], observed=True).size().unstack(fill_value=0)
    counts = counts.reindex(grid, fill_value=0)
    if counts.shape[0] < 10 or counts.shape[1] < 3:
        return []
    top = counts.sum().sort_values(ascending=False).index[:150]
    X = np.log1p(counts[top].to_numpy(dtype=float))
    X = X - X.mean(axis=0)
    try:
        _, sv, vt = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return []
    energy = np.cumsum(sv**2) / max((sv**2).sum(), 1e-12)
    k = int(min(np.searchsorted(energy, 0.9) + 1, max(1, X.shape[1] - 1)))
    P = vt[:k].T
    resid = X - X @ P @ P.T
    spe = pd.Series((resid**2).sum(axis=1), index=grid)
    z, _ = robust_past_z(spe, base_n, floor=max(1e-6, float(spe.median()) * 0.1))
    rows = []
    for ws in grid[(z >= 3.0).to_numpy() & _whole_windows(df, grid)]:
        r = pd.Series(resid[grid.get_loc(ws)], index=top)
        drivers = r.abs().sort_values(ascending=False).head(3)
        evs = [int(e) for e in drivers.index]
        g = df[(df["window"] == ws) & df[S.COL_EVENT_ID].isin(evs)]
        rows.append(_row(ws, "template_mix", z[ws], z_strength(z[ws]) * 0.8, "system", ",".join(map(str, evs)), {
            "spe": round(float(spe[ws]), 3), "driver_events": evs,
            "line_ids": g[S.COL_LINE_ID].head(MAX_EVIDENCE).tolist(),
            "why": f"unusual mix of message types (PCA residual z {z[ws]:.1f}), driven by events {evs}",
        }))
    return rows


def _param_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = [S.COL_LINE_ID, S.COL_TEMPLATE_ID, S.COL_PARAMS, "window", S.COL_ENTITY, S.COL_COMPONENT]
    cols += [S.COL_TIMESTAMP] if S.COL_TIMESTAMP in df.columns else []
    has_clean = S.COL_CLEAN in df.columns
    sub = df[df[S.COL_PARAMS].astype(str) != ""][cols + ([S.COL_CLEAN] if has_clean else [])]
    if sub.empty:
        return pd.DataFrame()
    # One template can hide several operations behind a <*> word ("Took <NUM> seconds to <*>"
    # covers both 'spawn' ~20 s and 'build' ~1 s). Mixing them makes the baseline useless, so
    # each masked variant common enough to have its own baseline gets one; rare variants pool.
    if has_clean:
        n = sub.groupby([S.COL_TEMPLATE_ID, S.COL_CLEAN])[S.COL_LINE_ID].transform("size")
        sub = sub.assign(variant=np.where(n >= PARAM_MIN_LINES, sub[S.COL_CLEAN].astype(str), "")).drop(columns=S.COL_CLEAN)
    else:
        sub = sub.assign(variant="")
    parts = sub[S.COL_PARAMS].astype(str).str.split("|")
    long = sub.drop(columns=S.COL_PARAMS).assign(val=parts).explode("val")
    long["pos"] = long.groupby(level=0).cumcount()
    long["val"] = pd.to_numeric(long["val"], errors="coerce")
    return long.dropna(subset=["val"])


def _categorical_positions(templates: dict[int, str]) -> set[tuple[int, int]]:
    """(template_id, k) where the k-th <NUM> directly follows a word like 'status:' or 'HTTP/'."""
    out = set()
    for tid, tpl in templates.items():
        k = -1
        for m in re.finditer(r"<NUM>", tpl):
            k += 1
            if CATEGORICAL_WORD_RE.search(tpl[max(0, m.start() - 12): m.start()]):
                out.add((tid, k))
    return out


def _duration_like_positions(templates: dict[int, str]) -> set[tuple[int, int]]:
    """(template_id, k) where the k-th <NUM> of the template sits next to a duration/size word."""
    out = set()
    for tid, tpl in templates.items():
        toks = tpl.split()
        k = -1
        for i, tok in enumerate(toks):
            for _ in range(tok.count("<NUM>")):  # params hold only masked numbers, in this order
                k += 1
                ctx = " ".join(toks[max(0, i - 2): i + 3])
                if DURATION_WORD_RE.search(ctx):
                    out.add((tid, k))
    return out


_UNIT_SECONDS = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0, "ms": 0.001, "msec": 0.001,
                 "millisecond": 0.001, "milliseconds": 0.001, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0}


def _time_units(texts: dict) -> dict:
    """(key, k) -> seconds per unit, where the k-th <NUM> is followed by an explicit time unit
    ('Took <NUM> seconds', '<NUM>ms'). Lets a slow operation be dated back to when it started."""
    out = {}
    for key, txt in texts.items():
        for k, m in enumerate(re.finditer(r"<NUM>\s*([A-Za-z]+)?", txt)):
            unit = (m.group(1) or "").lower()
            if unit in _UNIT_SECONDS:
                out[(key, k)] = _UNIT_SECONDS[unit]
    return out


def param_outlier_signals(df: pd.DataFrame, templates: dict[int, str]) -> list[dict]:
    long = _param_frame(df)
    if long.empty:
        return []
    # positions are counted in the masked text the params came from: the variant's own text when
    # it has one (a <*> can hold extra numbers), the template otherwise
    texts = {(int(t), v): (v or templates.get(int(t), "")) for t, v in long[[S.COL_TEMPLATE_ID, "variant"]].drop_duplicates().itertuples(index=False)}
    dur_k = _duration_like_positions(texts)
    cat_k = _categorical_positions(texts)
    unit_k = _time_units(texts)
    tv = list(zip(long[S.COL_TEMPLATE_ID].astype(int), long["variant"]))
    long = long[[((t, v), p) not in cat_k for (t, v), p in zip(tv, long["pos"])]]
    if long.empty:
        return []
    tv = list(zip(long[S.COL_TEMPLATE_ID].astype(int), long["variant"]))
    long = long.assign(dur=[((t, v), p) in dur_k for (t, v), p in zip(tv, long["pos"])],
                       unit_s=[unit_k.get(((t, v), p), np.nan) for (t, v), p in zip(tv, long["pos"])])
    key = [S.COL_TEMPLATE_ID, "variant", "pos"]
    stats = long.groupby(key)["val"].agg(["size", "median", "nunique"])
    stats = stats[(stats["size"] >= PARAM_MIN_LINES) & (stats["nunique"] >= 3)]
    if stats.empty:
        return []
    long = long.join(stats, on=key, how="inner")
    mad = long.groupby(key)["val"].transform(lambda x: np.median(np.abs(x - np.median(x))))
    scale = np.maximum(1.4826 * mad, np.maximum(np.abs(long["median"]) * 0.02, 1e-6))
    long["z"] = (long["val"] - long["median"]) / scale
    # durations/sizes are only abnormal when high; other numbers either way
    long["zs"] = np.where(long["dur"], long["z"], long["z"].abs())
    hits = long[long["zs"] >= PARAM_Z]
    # An outlier that is common (> 3 % of its baseline) is a heavy tail or second mode, not an
    # anomaly (e.g. 6.5 % of API calls are slow). Baselines are per template VARIANT (see
    # _param_frame), so 5 slow spawns out of 197 are 2.5 % of spawns, not lost among builds.
    share = hits.groupby(key)["val"].transform("size") / hits["size"]
    # A high duration must also matter in practice: z can be huge on a very tight baseline
    # (destroy taking 1.13 s vs 1.01 s), which no operator would page on.
    big = ~hits["dur"] | (hits["median"] <= 0) | (hits["val"] >= 1.25 * hits["median"])
    hits = hits[(share <= 0.03) & big]
    rows = []
    for (ws, tid, _variant, pos), g in hits.groupby(["window", *key]):
        zmax = float(g["zs"].max())
        is_dur = bool(g["dur"].iloc[0])
        strength = float(z_strength(zmax - 2.0)) * (1.0 if is_dur else 0.6)
        if is_dur and zmax >= 8.0:
            strength = max(strength, EXTREME)
        best = g.sort_values("zs", ascending=False)
        scope = best[S.COL_ENTITY].iloc[0] or best[S.COL_COMPONENT].iloc[0]
        tpl = templates.get(int(tid), "")
        extra = {}
        if is_dur and S.COL_TIMESTAMP in g.columns and g["unit_s"].notna().any():
            # "Took 42 s" logged at 21:08:10 means the slow operation ran from 21:07:28
            began = g[S.COL_TIMESTAMP] - pd.to_timedelta(g["val"] * g["unit_s"], unit="s")
            extra = {"span_start": str(began.min()), "span_end": str(g[S.COL_TIMESTAMP].max())}
        rows.append(_row(ws, "param_outlier", zmax, strength, scope, f"{int(tid)}:{int(pos)}", {
            **extra,
            "template_id": int(tid), "position": int(pos), "duration_like": is_dur,
            "values": [round(float(v), 3) for v in best["val"].head(5)],
            "normal_median": round(float(g["median"].iloc[0]), 3),
            "entities": [e for e in best[S.COL_ENTITY].head(5).tolist() if e],
            "line_ids": best[S.COL_LINE_ID].head(MAX_EVIDENCE).tolist(),
            "why": f"value {float(best['val'].iloc[0]):g} vs normal {float(g['median'].iloc[0]):g} "
                   f"(robust z {zmax:.1f}) in '{tpl[:70]}'",
        }))
    return rows


def volume_signals(df: pd.DataFrame, grid: pd.DatetimeIndex, base_n: int) -> list[dict]:
    n = df.groupby("window").size().reindex(grid, fill_value=0).astype(float)
    z, med = robust_past_z(np.log1p(n), base_n, floor=0.15)
    rows = []
    for ws in grid[(z.abs() >= 3.5) & _whole_windows(df, grid)]:
        kind = "spike" if z[ws] > 0 else "drop"
        g = df[df["window"] == ws]
        rows.append(_row(ws, "volume", z[ws], z_strength(abs(z[ws])) * 0.6, "system", kind, {
            "lines": int(n[ws]), "normal_lines": round(float(np.expm1(med.get(ws, 0) or 0)), 1),
            "line_ids": g[S.COL_LINE_ID].head(3).tolist(),
            "why": f"volume {kind}: {int(n[ws])} lines vs normal {float(np.expm1(med.get(ws, 0) or 0)):.0f} (robust z {z[ws]:.1f})",
        }))
    return rows


def build_signals(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    started = time.time()
    minutes = window_minutes(cfg)
    cols = [S.COL_LINE_ID, S.COL_TIMESTAMP, S.COL_COMPONENT, S.COL_LEVEL, S.COL_EVENT_ID, S.COL_TEMPLATE_ID,
            S.COL_CONTENT, S.COL_PARAMS, S.COL_ENTITY]
    if S.COL_CLEAN in pq.read_schema(cfg["paths"]["parsed"]).names:
        cols.append(S.COL_CLEAN)  # masked text: per-variant parameter baselines
    df = pq.read_table(cfg["paths"]["parsed"], columns=cols).to_pandas()
    df["window"] = df[S.COL_TIMESTAMP].dt.floor(f"{minutes}min")
    head = df[S.COL_CONTENT].astype(str).str.slice(0, 400)
    df["is_bad"] = df[S.COL_LEVEL].isin(S.SEVERE_LEVELS) | (
        ~df[S.COL_LEVEL].isin(["DEBUG"]) & head.str.contains(FAILURE_RE, na=False)
    )
    df = df.drop(columns=S.COL_CONTENT)
    del head

    feat = pd.read_parquet(cfg["paths"]["features"])
    grid = pd.DatetimeIndex(feat["window"])
    base_n = baseline_windows(len(grid), minutes)
    warmup_end = grid[min(len(grid) - 1, base_n)] if len(grid) else df[S.COL_TIMESTAMP].min()

    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        templates = {int(t["template_id"]): t["template"] for t in json.load(f)["templates"]}

    rows: list[dict] = []
    for name, fn in (
        ("error_rate", lambda: error_rate_signals(df, grid, base_n)),
        ("rare_template", lambda: rare_template_signals(df, warmup_end)),
        ("template_mix", lambda: template_mix_signals(df, grid, base_n)),
        ("param_outlier", lambda: param_outlier_signals(df, templates)),
        ("volume", lambda: volume_signals(df, grid, base_n)),
    ):
        try:
            rows.extend(fn())
        except Exception as exc:  # one broken detector must not stop the others
            log.warning(f"signal {name} failed: {exc}")

    sig = pd.DataFrame(rows, columns=SIGNAL_COLUMNS)
    if not sig.empty:
        sig = sig[sig["window_start"] >= warmup_end] if len(grid) > base_n + 2 else sig
        sig = sig.sort_values(["window_start", "strength"], ascending=[True, False]).reset_index(drop=True)
    sig.to_parquet(cfg["paths"]["signals"], index=False)

    summary = {
        "agent": "signals",
        "window_minutes": minutes,
        "baseline_windows": int(base_n),
        "windows": int(len(grid)),
        "signals": int(len(sig)),
        "by_signal": sig["signal"].value_counts().to_dict() if len(sig) else {},
        "extreme": int((sig["strength"] >= EXTREME).sum()) if len(sig) else 0,
        "seconds": round(time.time() - started, 1),
    }
    log.info(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    build_signals()
