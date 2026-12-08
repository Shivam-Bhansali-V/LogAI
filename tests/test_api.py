"""FastAPI endpoint tests using httpx ASGITransport."""

import asyncio

import httpx

from logpulse.api.server import app


async def _get(path: str):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.get(path)


def test_health_docs_and_datasets():
    r = asyncio.run(_get("/api/health"))
    assert r.status_code == 200
    assert r.json()["framework"] == "fastapi"

    docs = asyncio.run(_get("/docs"))
    assert docs.status_code == 200

    d = asyncio.run(_get("/api/datasets"))
    assert d.status_code == 200
    assert len(d.json()["datasets"]) >= 5


def test_cached_dataset_endpoints():
    for ds in ("bgl_2k", "hdfs_synthetic"):
        assert asyncio.run(_get(f"/api/overview?dataset={ds}")).status_code == 200
        assert asyncio.run(_get(f"/api/timeline?dataset={ds}")).status_code == 200
        assert asyncio.run(_get(f"/api/anomalies?dataset={ds}")).status_code == 200
        assert asyncio.run(_get(f"/api/root-cause?dataset={ds}")).status_code == 200
        assert asyncio.run(_get(f"/api/prediction?dataset={ds}")).status_code == 200


def test_a4_endpoints():
    for path in ("signals", "incidents", "graph", "precursors", "verification", "recommendations", "lines?ids=1,2"):
        r = asyncio.run(_get(f"/api/{path}{'&' if '?' in path else '?'}dataset=hdfs_synthetic"))
        assert r.status_code == 200, path
