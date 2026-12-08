"""Agent 2 (Skeptic): audits each Doctor candidate and confirms, downgrades or rejects it.

Checks (each note is PASS/FAIL with the numbers behind it):
  persistence  the episode lasts at least N windows (N = 1 on short files)
  agreement    at least two independent signals fired
  rhythm       the peak is beyond what comparable windows (same hour of day) usually reach
  noise        the peak is not just a dominant routine template with no errors
  extreme      one signal at strength >= EXTREME confirms on its own
"""

from __future__ import annotations

import json
import time
from collections import Counter

import pandas as pd

from logpulse.config import load_config
from logpulse.detection.doctor import fuse_windows
from logpulse.detection.signals import EXTREME
from logpulse.logger import get_logger
from logpulse.runmeta import window_minutes
from logpulse.state import CONFIRMED, DOWNGRADED, REJECTED, Finding

log = get_logger("skeptic")

RHYTHM_PERCENTILE = 0.85
ROUTINE_EVENT_SEVERE_SHARE = 0.10
ROUTINE_WINDOW_SEVERE_RATE = 0.05
SEVERE_CONFIRM_RATE = 0.15


def tag(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def run_skeptic(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    scfg = cfg["skeptic"]
    started = time.time()

    with open(cfg["paths"]["candidates"], "r", encoding="utf-8") as f:
        candidates = [Finding(**c) for c in json.load(f)]
    feat = pd.read_parquet(cfg["paths"]["features"]).set_index("window")
    minutes = window_minutes(cfg)
    sig = pd.read_parquet(cfg["paths"]["signals"])
    fused = fuse_windows(sig)["fused"] if not sig.empty else pd.Series(dtype=float)
    fused_all = fused.reindex(feat.index, fill_value=0.0)
    hours = pd.Series(feat.index.hour, index=feat.index)

    with open(cfg["paths"]["templates"], "r", encoding="utf-8") as f:
        catalog = json.load(f)
    severe_share = {e["event_id"]: e["severe_share"] for e in catalog["events"]}

    req_persist = int(scfg["persistence_windows"]) if len(feat) >= 40 else 1

    for c in candidates:
        start, end = pd.Timestamp(c.window_start), pd.Timestamp(c.window_end)
        peak = pd.Timestamp(c.peak_window)
        episode = feat.loc[start : end - pd.Timedelta(minutes=minutes)]
        row = feat.loc[peak] if peak in feat.index else episode.iloc[-1]
        notes = []

        n_win = len(episode)
        persistent = n_win >= req_persist
        notes.append(f"{tag(persistent)} persistence: lasted {n_win} window(s) ({n_win * minutes} min), needs {req_persist}")

        kinds = sorted({s["signal"] for s in c.signals})
        agree = len(kinds) >= 2
        notes.append(f"{tag(agree)} agreement: {len(kinds)} signal(s) ({', '.join(kinds)}), needs 2")

        comparable = fused_all[hours == peak.hour] if (hours == peak.hour).sum() >= 4 else fused_all
        pct = float((comparable < c.score).mean())
        beyond_rhythm = pct >= RHYTHM_PERCENTILE
        notes.append(f"{tag(beyond_rhythm)} rhythm: score {c.score:.2f} exceeds {pct:.0%} of comparable windows, needs {RHYTHM_PERCENTILE:.0%}")

        top_share = float(row["top_event_share"])
        top_sev = severe_share.get(int(row["top_event"]), 1.0)
        noisy = (
            top_share >= scfg["noisy_template_share"]
            and top_sev < ROUTINE_EVENT_SEVERE_SHARE
            and row["severe_rate"] < ROUTINE_WINDOW_SEVERE_RATE
            and kinds in (["template_mix"], ["volume"], ["template_mix", "volume"])
        )
        notes.append(f"{tag(not noisy)} noise: top event share {top_share:.0%}, its severe share {top_sev:.0%}")

        strongest = max(c.signals, key=lambda s: s["strength"], default={"signal": "", "strength": 0.0})
        extreme = strongest["strength"] >= EXTREME
        notes.append(f"{tag(extreme)} extreme: strongest signal {strongest['signal']} at {strongest['strength']:.2f}, confirms alone at {EXTREME}")
        notes.append(f"INFO severe lines in episode: {int(episode['n_severe'].sum())}; scope: {c.scope}")

        passes = int(persistent) + int(agree) + int(beyond_rhythm)
        if extreme and not noisy:
            c.verdict = CONFIRMED
        elif noisy:
            c.verdict = REJECTED
        elif passes == 3 or (passes == 2 and row["severe_rate"] >= SEVERE_CONFIRM_RATE):
            c.verdict = CONFIRMED
        elif passes >= 2:
            c.verdict = DOWNGRADED
        else:
            c.verdict = REJECTED
        c.skeptic_notes = notes

    candidates.sort(key=lambda c: ({CONFIRMED: 0, DOWNGRADED: 1, REJECTED: 2}[c.verdict], -c.score))
    counts = Counter(c.verdict for c in candidates)
    summary = {
        "candidates": len(candidates),
        "confirmed": counts[CONFIRMED],
        "downgraded": counts[DOWNGRADED],
        "rejected": counts[REJECTED],
    }
    with open(cfg["paths"]["verified"], "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "findings": [c.to_dict() for c in candidates]}, f, indent=2)

    result = {"agent": "skeptic", **summary, "seconds": round(time.time() - started, 1)}
    log.info(f"Done: {result}")
    return result


if __name__ == "__main__":
    run_skeptic()
