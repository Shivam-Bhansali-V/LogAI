"""Install Loghub and local repo datasets into data/raw/ for multi-dataset testing."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HACKATON_ROOT = PROJECT_ROOT.parent  # c:/Users/Koushik/Desktop/hackaton
LOGHUB_DIR = HACKATON_ROOT / "loghub"
LOGPULSE_RAW_DIR = HACKATON_ROOT / "logpulse" / "data" / "raw"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)
    return True


def generate_synthetic_hdfs(out_log: Path, out_labels: Path, n_lines: int = 25000, seed: int = 42) -> None:
    """Generate a realistic HDFS-like log with pre-failure ramps, rare templates, and timeouts."""
    rng = random.Random(seed)
    out_log.parent.mkdir(parents=True, exist_ok=True)

    start_ts = datetime(2025, 11, 8, 18, 0, 0)
    # 3 failure windows at ~45m, ~110m, ~160m out of 180 minutes
    failure_peaks = [45 * 60, 110 * 60, 160 * 60]
    total_seconds = 180 * 60

    block_labels: dict[str, str] = {}
    lines: list[str] = []

    normal_templates = [
        ("INFO", "dfs.DataNode$DataXceiver", "Receiving block {blk} src: /10.251.{a}.{b}:50010 dest: /10.251.{c}.{d}:50010"),
        ("INFO", "dfs.DataNode$PacketResponder", "PacketResponder {pid} for block {blk} terminating"),
        ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.allocateBlock: /mnt/hadoop/mapred/system/{blk}. {blk}"),
        ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.{a}.{b}:50010 is added to {blk} size 67108864"),
        ("INFO", "dfs.DataNode$PacketResponder", "Received block {blk} of size 67108864 from /10.251.{a}.{b}"),
    ]
    ramp_templates = [
        ("WARN", "dfs.DataNode$DataXceiver", "10.251.{a}.{b}:50010:DataXceiver: java.net.SocketTimeoutException: 60000 millis timeout while waiting for channel for {blk}"),
        ("WARN", "dfs.DataNode$PacketResponder", "PacketResponder {blk} {pid} Exception java.io.IOException: Connection reset by peer retry attempt {pid}"),
        ("ERROR", "dfs.DataNode$DataXceiver", "writeBlock {blk} received exception java.io.IOException: Could not read from stream timeout"),
    ]
    failure_templates = [
        ("ERROR", "dfs.FSNamesystem", "BLOCK* NameSystem.delete: {blk} is added to invalidSet of 10.251.{a}.{b}:50010"),
        ("ERROR", "dfs.FSDataset", "Unexpected error trying to delete block {blk}. BlockInfo not found in volumeMap"),
        ("FATAL", "dfs.DataNode", "Fatal pipeline failure for {blk}: replica corruption detected after 3 retries"),
    ]

    for i in range(n_lines):
        sec = int((i / n_lines) * total_seconds)
        ts = start_ts + timedelta(seconds=sec)
        date_str = ts.strftime("%y%m%d")
        time_str = ts.strftime("%H%M%S")
        pid = rng.randint(10, 999)

        # Determine proximity to an injected failure peak (ramp starts 12 min before peak)
        in_ramp = any((peak - 720) <= sec < (peak - 120) for peak in failure_peaks)
        in_fail = any((peak - 120) <= sec <= (peak + 180) for peak in failure_peaks)

        blk = f"blk_{rng.randint(100000000, 999999999)}"
        if in_fail and rng.random() < 0.55:
            blk = f"blk_fail_{sec // 60}_{rng.randint(1, 25)}"
            block_labels[blk] = "Anomaly"
            lvl, comp, tmpl = rng.choice(failure_templates)
        elif in_ramp and rng.random() < 0.35:
            blk = f"blk_fail_{(sec + 180) // 60}_{rng.randint(1, 25)}"
            block_labels[blk] = "Anomaly"
            lvl, comp, tmpl = rng.choice(ramp_templates)
        else:
            block_labels.setdefault(blk, "Normal")
            lvl, comp, tmpl = rng.choice(normal_templates)

        msg = tmpl.format(
            blk=blk,
            pid=pid,
            a=rng.randint(10, 250),
            b=rng.randint(1, 254),
            c=rng.randint(10, 250),
            d=rng.randint(1, 254),
        )
        lines.append(f"{date_str} {time_str} {pid} {lvl} {comp}: {msg}\n")

    with open(out_log, "w", encoding="utf-8") as f:
        f.writelines(lines)

    with open(out_labels, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["BlockId", "Label"])
        for blk, lbl in sorted(block_labels.items()):
            writer.writerow([blk, lbl])


def install_all(include_full_bgl: bool = True) -> dict:
    installed: list[str] = []

    # 1. BGL 2k & optional 500k subset of full BGL.log
    if copy_if_exists(LOGHUB_DIR / "BGL" / "BGL_2k.log", RAW_DIR / "bgl" / "BGL_2k.log"):
        installed.append("bgl/BGL_2k.log")

    bgl_full_src = LOGPULSE_RAW_DIR / "bgl" / "BGL.log"
    bgl_full_dst = RAW_DIR / "bgl" / "BGL.log"
    if include_full_bgl and bgl_full_src.exists():
        bgl_full_dst.parent.mkdir(parents=True, exist_ok=True)
        if not bgl_full_dst.exists():
            # Copy first 500,000 lines so it runs quickly on laptops while preserving rich history
            with open(bgl_full_src, "r", encoding="utf-8", errors="replace") as src_f, \
                 open(bgl_full_dst, "w", encoding="utf-8") as dst_f:
                for idx, line in enumerate(src_f):
                    if idx >= 500_000:
                        break
                    dst_f.write(line)
        installed.append("bgl/BGL.log (500k subset)")

    # 2. OpenStack full labeled dataset
    os_files = ["openstack_abnormal.log", "openstack_normal1.log", "openstack_normal2.log", "anomaly_labels.txt"]
    for fname in os_files:
        if copy_if_exists(LOGPULSE_RAW_DIR / "openstack" / fname, RAW_DIR / "openstack" / fname):
            installed.append(f"openstack/{fname}")

    # 3. HDFS 2k + templates + synthetic failure ramp
    if copy_if_exists(LOGHUB_DIR / "HDFS" / "HDFS_2k.log", RAW_DIR / "hdfs" / "HDFS_2k.log"):
        installed.append("hdfs/HDFS_2k.log")
    copy_if_exists(LOGHUB_DIR / "HDFS" / "HDFS_templates.csv", RAW_DIR / "hdfs" / "HDFS_templates.csv")

    syn_log = RAW_DIR / "hdfs" / "hdfs_synthetic.log"
    syn_lbl = RAW_DIR / "hdfs" / "anomaly_label_synthetic.csv"
    if not syn_log.exists():
        generate_synthetic_hdfs(syn_log, syn_lbl)
    installed.append("hdfs/hdfs_synthetic.log (synthetic)")

    # 4. All 16 Loghub 2k datasets into data/raw/loghub_2k/
    if LOGHUB_DIR.exists():
        for log_file in sorted(LOGHUB_DIR.glob("*/*_2k.log")):
            dst = RAW_DIR / "loghub_2k" / log_file.name
            if copy_if_exists(log_file, dst):
                installed.append(f"loghub_2k/{log_file.name}")

    return {"installed_count": len(installed), "files": installed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-full-bgl", action="store_true", help="Skip copying 500k BGL.log subset")
    args = parser.parse_args()
    res = install_all(include_full_bgl=not args.no_full_bgl)
    print(f"Installed {res['installed_count']} dataset artifacts:")
    for item in res["files"]:
        print(f"  - {item}")
