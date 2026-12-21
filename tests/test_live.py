"""Live feed tests. The public sources are replaced with small recorded-style samples, so no network is needed."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as appmod  # noqa: E402
import live  # noqa: E402

client = TestClient(appmod.app)

GP_A = "OBJECT_NAME,NORAD_CAT_ID,MEAN_MOTION\nISS (ZARYA),25544,15.5\nHST,20580,15.1\n"
GP_B = "OBJECT_NAME,NORAD_CAT_ID,MEAN_MOTION\nHST,20580,15.1\nCOSMOS 2251 DEB,34000,14.2\n"
KP = [["time_tag", "Kp", "a_running", "station_count"], ["2026-12-19 00:00:00.000", "2.33", "9", "8"], ["2026-12-19 03:00:00.000", "3.67", "18", "8"]]
F107 = [{"time_tag": "2026-12-19T00:00:00", "flux": 141.0}]
PLASMA = [{"time_tag": "2026-12-19T10:00:00Z", "proton_density": 4.1, "proton_speed": 432.0, "proton_temperature": 90000, "source": "DSCOVR", "active": True}]
MAG = [{"time_tag": "2026-12-19T10:00:00Z", "bx_gsm": 1, "by_gsm": 2, "bz_gsm": -3.5, "bt": 5.1, "source": "DSCOVR", "active": True}]


@pytest.fixture(autouse=True)
def clean():
    live._cache.clear()
    yield
    live._cache.clear()


def test_merge_dedupes_and_keeps_one_header():
    out = live.merge_csv([GP_A, GP_B]).strip().splitlines()
    assert out[0].startswith("OBJECT_NAME")
    assert len(out) == 4  # header + ISS, HST, COSMOS


def test_gp_endpoint_and_cache(monkeypatch):
    calls = []

    async def fake(url, params=None, timeout=0):
        calls.append(params["GROUP"])
        return GP_A if params["GROUP"] == "active" else GP_B

    monkeypatch.setattr(live, "fetch_text", fake)
    r = client.get("/api/live/gp?groups=active,debris")
    assert r.status_code == 200 and "COSMOS 2251 DEB" in r.text and "ISS (ZARYA)" in r.text
    assert r.headers["x-stale"] == "0"
    n = len(calls)
    client.get("/api/live/gp?groups=active,debris")
    assert len(calls) == n  # second call came from the cache


def test_unknown_group_rejected():
    assert client.get("/api/live/gp?groups=nonsense").status_code == 400


def test_stale_copy_served_when_source_fails(monkeypatch):
    async def ok(url, params=None, timeout=0):
        return GP_A

    monkeypatch.setattr(live, "fetch_text", ok)
    assert client.get("/api/live/gp?groups=stations").status_code == 200
    live._cache["gp:stations"] = (live._cache["gp:stations"][0] - 99999, live._cache["gp:stations"][1])

    async def down(url, params=None, timeout=0):
        raise RuntimeError("offline")

    monkeypatch.setattr(live, "fetch_text", down)
    r = client.get("/api/live/gp?groups=stations")
    assert r.status_code == 200 and r.headers["x-stale"] == "1"


def test_error_when_no_cache_and_source_down(monkeypatch):
    async def down(url, params=None, timeout=0):
        raise RuntimeError("offline")

    monkeypatch.setattr(live, "fetch_text", down)
    assert client.get("/api/live/satcat").status_code == 502


def test_weather_shape(monkeypatch):
    data = {"/products/noaa-planetary-k-index.json": KP, "/json/f107_cm_flux.json": F107, "/json/rtsw/rtsw_wind_1m.json": PLASMA, "/json/rtsw/rtsw_mag_1m.json": MAG}

    async def fake(path):
        return data[path]

    monkeypatch.setattr(live, "_json", fake)
    r = client.get("/api/live/spaceweather").json()
    day = r["days"][0]
    assert day["date"] == "2026-12-19" and day["kp"][0] == 2.33 and day["kp"][1] == 3.67 and day["kpMax"] == 3.67
    assert day["f107"] == 141.0 and day["ap"] == 13.5
    assert r["wind"]["speedKms"] == 432.0 and r["wind"]["density"] == 4.1 and r["wind"]["bz"] == -3.5 and r["wind"]["source"] == "DSCOVR"


def test_asteroid_parser():
    feed = {"near_earth_objects": {"2026-12-19": [{"id": "1", "name": "(2026 AB)", "is_potentially_hazardous_asteroid": True, "nasa_jpl_url": "u",
            "estimated_diameter": {"meters": {"estimated_diameter_min": 10, "estimated_diameter_max": 30}},
            "close_approach_data": [{"close_approach_date_full": "2026-Dec-19 12:00", "epoch_date_close_approach": 5, "relative_velocity": {"kilometers_per_second": "12.5"}, "miss_distance": {"kilometers": "768800", "lunar": "2.0"}}]}]}}
    a = live.build_asteroids(feed)[0]
    assert a["name"] == "2026 AB" and a["lunar"] == 2.0 and a["diameterM"] == 20 and a["hazardous"] and a["velKms"] == 12.5


def test_provider_refresh_cadence_respects_published_updates():
    assert live.TTL["gp"] == 2 * 3600
    assert live.TTL["conj"] == 14 * 3600
    assert live.TTL["wx"] <= 60
