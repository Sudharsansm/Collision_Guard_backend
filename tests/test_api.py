import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as appmod  # noqa: E402

client = TestClient(appmod.app)


def fake_esa_csv(n_events=40, seed=1) -> bytes:
    """Synthetic file in the ESA layout: several warnings per event, some past the 2 day cutoff."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        base = rng.uniform(-25, -4)
        for t in sorted(rng.uniform(0.3, 7, 6), reverse=True):
            row = {f: rng.normal(size=1)[0] for f in appmod.FEATURES if f != "c_object_type"}
            row.update(
                event_id=e + 1, time_to_tca=t, risk=base + rng.normal(0, 1),
                miss_distance=rng.uniform(50, 20000), relative_speed=rng.uniform(100, 15000),
                relative_position_r=rng.normal(0, 300), relative_position_t=rng.normal(0, 3000),
                relative_position_n=rng.normal(0, 300), t_sigma_r=40, t_sigma_t=900, t_sigma_n=60,
                c_sigma_r=80, c_sigma_t=1500, c_sigma_n=90, t_j2k_sma=7000, t_j2k_ecc=0.001,
                t_j2k_inc=98, c_object_type=rng.choice(["DEBRIS", "PAYLOAD", "UNSEEN"]),
            )
            rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False).encode()


def test_health():
    r = client.get("/api/health").json()
    assert r["n_features"] == 103 and len(r["model_sha256"]) == 64


def test_model_info():
    r = client.get("/api/model").json()
    assert r["importances"][0]["feature"] == "max_risk_scaling"
    assert r["threshold_high"] == pytest.approx(-7.1459, abs=1e-3)
    assert r["report"]["n_events"] == 2389


def test_events():
    r = client.get("/api/events", params={"level": "high", "limit": 10}).json()
    assert r["count"] == 77 and len(r["events"]) == 10
    assert all(e["level"] == "HIGH" for e in r["events"])


def test_predict_flags_partial_inputs():
    r = client.post("/api/predict", json={"time_to_tca": 3.0, "miss_distance": 400}).json()
    assert r["reliable"] is False and r["inputs_supplied"] == 2 and r["note"]
    assert r["prediction"] is None and r["level"] == "UNASSESSED"


def test_predict_full_inputs():
    full = {f: 0.5 for f in appmod.FEATURES if f != "c_object_type"}
    full["c_object_type"] = "PAYLOAD"
    response = client.post("/api/predict", json=full)
    if appmod.TRAINED_SKLEARN != appmod.sklearn.__version__:
        assert response.status_code == 503
        assert "runtime mismatch" in response.json()["detail"].lower()
    else:
        r = response.json()
        assert r["reliable"] is True and r["level"] in {"LOW", "WATCH", "HIGH"}
        assert r["prediction"] is not None


def test_score_csv():
    response = client.post("/api/score-csv", files={"file": ("x.csv", io.BytesIO(fake_esa_csv()), "text/csv")})
    if appmod.TRAINED_SKLEARN != appmod.sklearn.__version__:
        assert response.status_code == 503
        return
    r = response.json()
    assert r["count"] == 40
    e = r["events"][0]
    assert {"prediction", "level", "rel_pos", "t_sigma", "t_orbit", "time_to_tca"} <= e.keys()
    assert all(ev["time_to_tca"] >= 2 for ev in r["events"])  # only warnings issued 2+ days out
    assert r["events"] == sorted(r["events"], key=lambda x: -x["prediction"])
    assert r["psi"] is not None and r["input_coverage"] > 0.9


def test_score_csv_rejects_wrong_file():
    bad = b"a,b\n1,2\n"
    r = client.post("/api/score-csv", files={"file": ("x.csv", io.BytesIO(bad), "text/csv")})
    assert r.status_code == 422 and "event_id" in r.json()["detail"]


def test_selftest_reports_runtime_mismatch_without_crashing():
    r = client.get("/api/selftest").json()
    assert len(r["checks"]) == 4
    if appmod.TRAINED_SKLEARN != appmod.sklearn.__version__:
        version = next(c for c in r["checks"] if c["name"] == "scikit-learn version")
        assert version["status"] == "warn"
        prediction = next(c for c in r["checks"] if c["name"] == "Prediction in valid range")
        assert prediction["status"] == "fail"
    else:
        assert all(c["status"] == "ok" for c in r["checks"]), r
