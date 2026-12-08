"""Tests for multi-dataset adapters and auto-detection."""

from logpulse.adapters.base import STANDARD_COLUMNS, auto_detect_adapter, parse_with_adapter
from logpulse.config import PROJECT_ROOT, load_datasets_registry


def test_bgl_adapter():
    lines = [
        "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected\n",
        "KERNMNTF 1117840000 2005.06.03 R02-M1-N4-C:J12-U11 2005-06-03-16.06.40.000000 R02-M1-N4-C:J12-U11 RAS KERNEL FATAL machine check interrupt\n",
    ]
    df, bad = parse_with_adapter(lines, "bgl")
    assert bad == 0
    assert list(df.columns) == STANDARD_COLUMNS
    assert len(df) == 2
    assert bool(df.loc[0, "is_alert"]) is False
    assert bool(df.loc[1, "is_alert"]) is True
    assert df.loc[1, "midplane"] == "R02-M1"


def test_hdfs_adapter():
    lines = [
        "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating\n",
        "081109 203807 222 WARN dfs.DataNode$DataXceiver: java.net.SocketTimeoutException: timeout for blk_999\n",
    ]
    df, bad = parse_with_adapter(lines, "hdfs")
    assert bad == 0
    assert len(df) == 2
    assert df.loc[0, "trace_id"] == "blk_38865049064139660"
    assert df.loc[1, "level"] == "WARNING"
    assert df.loc[1, "error_code"] == "SocketTimeoutException"


def test_openstack_adapter():
    lines = [
        'nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b-2096-447d-96ea-a692162415ae 113d - - - -] 10.11.10.1 "GET /v2/servers HTTP/1.1" status: 200 len: 1893 time: 0.24\n',
        'nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:01:04.500 2931 ERROR nova.compute.manager [req-3ea4052c-895d-4b64-9e2d-04d64c4d94ab - - - - -] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] Failed to spawn VM\n',
    ]
    df, bad = parse_with_adapter(lines, "openstack")
    assert bad == 0
    assert len(df) == 2
    assert not df["is_alert"].any()  # labels are mapped offline by scripts/evaluate.py
    assert df.loc[1, "trace_id"] == "544fd51c-4edc-4780-baae-ba1d80a0acfc"


def test_jsonl_adapter():
    lines = [
        '{"timestamp": "2026-01-01T10:00:00Z", "level": "ERROR", "service": "auth-api", "trace_id": "req-1", "message": "TokenValidationError: expired"}\n',
        '{"timestamp": "2026-01-01T10:00:05Z", "level": "INFO", "service": "auth-api", "message": "ok"}\n',
    ]
    df, _ = parse_with_adapter(lines, "generic")
    assert len(df) == 2
    assert df.loc[0, "component"] == "auth-api"
    assert df.loc[0, "level"] == "ERROR"
    assert str(df.loc[1, "timestamp"]) == "2026-01-01 10:00:05"


def test_generic_text_multiline_and_no_invented_time():
    lines = [
        "2026-01-01 10:01:00 [payment-svc] WARN Retrying gateway timeout after 3000ms\n",
        "2026-01-01 10:01:02 payment-svc: ERROR call failed\n",
        "Traceback (most recent call last):\n",
        '  File "x.py", line 3, in f\n',
        "ConnectionRefusedError: connection refused\n",
    ]
    df, _ = parse_with_adapter(lines, "generic", dataset_meta={"_ts_layout": "iso"})
    assert len(df) == 2  # the traceback is joined onto its record
    assert df.loc[0, "component"] == "payment-svc"
    assert "ConnectionRefusedError" in df.loc[1, "content"]
    assert df.loc[1, "level"] == "ERROR"

    plain = ["no time here, connection refused\n", "still nothing\n"]
    seq, _ = parse_with_adapter(plain, "generic", dataset_meta={"_ts_layout": None})
    assert len(seq) == 2 and seq["timestamp"].isna().all()  # the reader switches to sequence mode


def test_installed_loghub_datasets_parse():
    registry = load_datasets_registry()
    for ds_id in ("bgl_2k", "hdfs_2k", "openstack_2k", "spark_2k", "apache_2k", "linux_2k"):
        meta = registry[ds_id]
        path = PROJECT_ROOT / meta["path"]
        assert path.exists(), f"Missing dataset {path}"
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            sample = [f.readline() for _ in range(50)]
        df, _ = parse_with_adapter(sample, meta["adapter"], dataset_meta=meta)
        assert len(df) > 30


def test_auto_detect():
    assert auto_detect_adapter(PROJECT_ROOT / "data/raw/bgl/BGL_2k.log") == "bgl"
    assert auto_detect_adapter(PROJECT_ROOT / "data/raw/hdfs/HDFS_2k.log") == "hdfs"
    assert auto_detect_adapter(PROJECT_ROOT / "data/raw/openstack") == "openstack"
