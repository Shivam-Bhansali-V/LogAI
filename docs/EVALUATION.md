# Offline evaluation

`scripts/evaluate.py` is the only script that compares LogAI with ground truth. The live
pipeline never reads labels.

```bash
python scripts/evaluate.py --run output/<run> [--dataset auto|bgl|openstack|hdfs|thunderbird] [--raw <label file>] [--horizon 60min] [--gap 30min] [--clean-before 60min]
```

It writes `<run>/evaluation.json` and prints a table.

## Ground truth

- **BGL / Thunderbird**: `labels.parquet` (`is_alert`).
- **OpenStack**: VM UUIDs in `anomaly_labels.txt`. A record is abnormal if its entity, trace id or text names one of them.
- **HDFS**: `anomaly_label.csv`. A record is abnormal if its block is labelled Anomaly.
- **Incidents**: abnormal records in time order. A gap longer than `--gap` starts a new incident.

## What counts

- **Window precision/recall/F1**: flagged windows against windows that contain at least one abnormal record.
- **Incident recall**: an incident counts as caught if any flagged window overlaps `[start - horizon, end]`.
- **Alarm**: flagged windows less than `--gap` apart merge into one alarm. The alarm time is the *end* of its first window, which is the moment the system could actually have spoken up.
- **Alarm precision / false alarms per day**: an alarm is a hit if it overlaps `[start - horizon, end]` of some incident.
- **Early warning (strict)**: an alarm only counts if no incident is in progress at the alarm time and none started within `--clean-before` before it. It is an early warning if a new incident starts within `--horizon` after the alarm time. Lead time is that gap, reported as a median and in buckets of 0–15, 15–30, 30–60 and 60–120 min.
- **Warm-up**: the first 10% of windows is excluded, both flags and incident starts, because the detectors are still learning what normal looks like.

## Baselines

- **Any-error**: flag every window that has an ERROR/SEVERE/FATAL record. If LogAI cannot beat this, the signals add nothing.
- **Chance**: the detector's own flag vector, shifted in a circle by 10 random offsets (seed 0, between 10% and 90% of the length). Same number and shape of alarms, random timing. `lift_over_chance` is detector / chance.

## Precursor check

For each precursor in `precursors.json`: how often its windows are followed by a labelled
incident within the horizon, compared with the same rate for any window.

## BGL proof

`evaluation/bgl_proof.py`, BGL only. Logistic regression on the label-free window features,
predicting "a labelled incident starts in the next 3 windows", strict chronological split
(first 65% train), `class_weight="balanced"`, compared with the any-error baseline. This is
evidence that the features carry predictive information. It is never used live.
