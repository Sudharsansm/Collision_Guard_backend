"""Collision Guard API.

Serves the trained collision-risk model (a scikit-learn pipeline trained on the ESA
Collision Avoidance Challenge data) and the self-monitoring checks used by the UI.

The model predicts log10(collision probability) of the FINAL conjunction report, from the
latest conjunction data message (CDM) issued at least 2 days before closest approach.
It needs the full ESA-format CDM feature set. With only a few inputs it returns a flat
value (about -24), so /api/predict reports how many inputs were supplied.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from live import router as live_router

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE / "model" / "collision_model.joblib"))
META_PATH = BASE / "model" / "model_meta.json"
CANARY_PATH = BASE / "model" / "canary.json"
PRED_PATH = BASE / "data" / "predictions.csv"
REPORT_PATH = BASE / "data" / "model_report.json"
DIST = BASE.parent / "dist"

STARTED = time.time()
MAX_UPLOAD_MB = 250
HIGH_RISK_LOG10 = -6.0  # "high risk" definition used when the model was evaluated

ACTIONS = {
    "HIGH": "Analyse an avoidance manoeuvre",
    "WATCH": "Request new tracking data",
    "LOW": "Continue monitoring",
}

# ---------------------------------------------------------------- model loading
_bundle = joblib.load(MODEL_PATH)
MODEL = _bundle["model"]
FEATURES: list[str] = list(_bundle["features"])
CATEGORIES: dict[str, list[str]] = _bundle["categories"]
THRESHOLD: float = float(_bundle["threshold"])
TARGET: str = _bundle["target"]  # "risk"
MODEL_SHA = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
META = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
TRAINED_SKLEARN = META.get("trained_sklearn")

_forest = MODEL.steps[-1][1]
IMPORTANCES = sorted(zip(FEATURES, _forest.feature_importances_), key=lambda t: -t[1])

REPORT = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else None
REF_EDGES = [-30.01, -25, -20, -15, -10, -6, -4, 0.01]
REF_HIST: list[float] | None = None
if PRED_PATH.exists():
    _ref = pd.read_csv(PRED_PATH)["prediction"].to_numpy()
    REF_HIST = (np.histogram(_ref, bins=REF_EDGES)[0] / len(_ref)).tolist()


# ---------------------------------------------------------------- helpers
def level_for(pred: float) -> str:
    if pred >= THRESHOLD:
        return "HIGH"
    if pred >= THRESHOLD - 2:
        return "WATCH"
    return "LOW"


def clean(value):
    """Make a value JSON safe (NaN/inf -> None, numpy -> python)."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if value is pd.NA or value is None:
        return None
    return value


def encode(frame: pd.DataFrame) -> pd.DataFrame:
    """Same encoding as training: categories -> codes, numbers -> float, junk -> NaN."""
    frame = frame.copy()
    missing = [col for col in FEATURES if col not in frame.columns]
    if missing:
        frame = pd.concat([frame, pd.DataFrame(np.nan, index=frame.index, columns=missing)], axis=1)
    for col, levels in CATEGORIES.items():
        mapping = {level: code for code, level in enumerate(levels)}
        # Equivalent to pd.Categorical(..., categories=levels).codes (unknown/missing -> -1),
        # but future-proof: pandas is deprecating Categorical construction with out-of-category
        # values and will raise instead of silently coding them as -1.
        frame[col] = frame[col].astype(str).map(mapping).fillna(-1).astype(int)
    out = frame[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.mask(out.abs() > 1e30)


def predict_frame(frame: pd.DataFrame) -> np.ndarray:
    # scikit-learn does not guarantee cross-version compatibility for joblib artefacts.
    # Fail closed instead of producing a potentially corrupted risk estimate.
    if TRAINED_SKLEARN and TRAINED_SKLEARN != sklearn.__version__:
        raise HTTPException(
            503,
            f"Model runtime mismatch: artefact trained with scikit-learn {TRAINED_SKLEARN}, "
            f"but server is running {sklearn.__version__}. Install backend/requirements.txt.",
        )
    return MODEL.predict(encode(frame))


def input_quality(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row valid-input coverage and count.

    A value counts only when it can actually reach the model as a finite number
    or a recognised category. Unknown category labels and NaN/inf do not count.
    """
    encoded = encode(frame)
    valid = encoded.notna()
    for col, levels in CATEGORIES.items():
        if col in frame.columns:
            recognised = frame[col].notna() & frame[col].astype(str).isin(levels)
            valid[col] = recognised.to_numpy()
        else:
            valid[col] = False
    counts = valid.sum(axis=1).to_numpy(dtype=int)
    return counts / max(len(FEATURES), 1), counts


def psi(pred: np.ndarray) -> float | None:
    """Population stability index of new predictions against the held-out reference."""
    if REF_HIST is None or len(pred) < 30:
        return None
    new = np.histogram(np.clip(pred, -30, 0), bins=REF_EDGES)[0] / len(pred)
    eps = 1e-4
    ref = np.maximum(np.array(REF_HIST), eps)
    new = np.maximum(new, eps)
    return float(np.sum((new - ref) * np.log(new / ref)))


def prepare_events(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Mirror the training notebook.

    One row per event: the latest warning issued at least 2 days before closest approach.
    Adds n_warnings and current_risk (the risk reported on that warning).
    """
    notes: list[str] = []
    cols = {c.strip().lower(): c for c in df.columns}
    for need in ("event_id", "time_to_tca", "risk"):
        if need not in cols:
            raise HTTPException(
                422,
                f"Column '{need}' is missing. Upload the ESA-format file, for example "
                "Collision_Avoidance_Challenge_test_data.csv.",
            )
    df = df.rename(columns={cols["event_id"]: "event_id", cols["time_to_tca"]: "time_to_tca", cols["risk"]: "risk"})
    df = df.dropna(subset=["risk"]).drop_duplicates()
    final = df.sort_values("time_to_tca").groupby("event_id")["risk"].first()
    last_tca = df.groupby("event_id")["time_to_tca"].min()
    early = df[df["time_to_tca"] >= 2].sort_values("time_to_tca")
    if early.empty:
        raise HTTPException(422, "No warnings issued 2 or more days before closest approach.")
    n = early.groupby("event_id").size()
    data = early.groupby("event_id").head(1).set_index("event_id")
    data["n_warnings"] = n
    data["current_risk"] = data["risk"]
    # the true final risk is only known when a later warning (< 2 days) exists
    actual = final.loc[data.index].where(last_tca.loc[data.index] < 2)
    missing = [c for c in FEATURES if c not in data.columns and c not in ("n_warnings", "current_risk")]
    if missing:
        notes.append(f"{len(missing)} model inputs are absent from the file and were treated as missing.")
    return data, actual, notes


def row_geometry(r: pd.Series) -> dict:
    g = lambda k: (None if k not in r or pd.isna(r[k]) else float(r[k]))
    return {
        "miss_distance": g("miss_distance"),
        "relative_speed": g("relative_speed"),
        "rel_pos": [g("relative_position_r"), g("relative_position_t"), g("relative_position_n")],
        "rel_vel": [g("relative_velocity_r"), g("relative_velocity_t"), g("relative_velocity_n")],
        "t_sigma": [g("t_sigma_r"), g("t_sigma_t"), g("t_sigma_n")],
        "c_sigma": [g("c_sigma_r"), g("c_sigma_t"), g("c_sigma_n")],
        "t_orbit": {"sma_km": g("t_j2k_sma"), "ecc": g("t_j2k_ecc"), "inc_deg": g("t_j2k_inc")},
        "c_orbit": {"sma_km": g("c_j2k_sma"), "ecc": g("c_j2k_ecc"), "inc_deg": g("c_j2k_inc")},
        "latitude": g("geocentric_latitude"),
        "mission_id": g("mission_id"),
        "c_object_type": None if "c_object_type" not in r or pd.isna(r["c_object_type"]) else str(r["c_object_type"]),
        "f10": g("F10"),
        "ap": g("AP"),
        "ssn": g("SSN"),
    }


# ---------------------------------------------------------------- app
app = FastAPI(title="Collision Guard API", version="1.0")
_default_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
_allowed_origins = [x.strip().rstrip("/") for x in os.environ.get("FRONTEND_ORIGINS", ",".join(_default_origins)).split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"] ,
)


app.include_router(live_router)


@app.get("/api/health")
def health():
    version_ok = TRAINED_SKLEARN is None or TRAINED_SKLEARN == sklearn.__version__
    return clean(
        {
            "status": "ok" if version_ok else "degraded",
            "uptime_s": round(time.time() - STARTED, 1),
            "sklearn": sklearn.__version__,
            "trained_sklearn": TRAINED_SKLEARN,
            "sklearn_matches": version_ok,
            "model_sha256": MODEL_SHA,
            "n_features": len(FEATURES),
        }
    )


@app.get("/api/model")
def model_info():
    return clean(
        {
            "target": "log10 collision probability of the final report",
            "task": "regression",
            "threshold_high": THRESHOLD,
            "threshold_watch": THRESHOLD - 2,
            "high_risk_definition_log10": HIGH_RISK_LOG10,
            "features": FEATURES,
            "categories": CATEGORIES,
            "importances": [{"feature": f, "importance": float(i)} for f, i in IMPORTANCES[:15]],
            "report": REPORT,
            "reference_hist": {"edges": REF_EDGES, "share": REF_HIST},
            "trained_on": "ESA Collision Avoidance Challenge training set",
        }
    )


@app.get("/api/events")
def events(level: str | None = None, limit: int = 500):
    """Held-out events with the model's real predictions (from predictions.csv)."""
    if not PRED_PATH.exists():
        raise HTTPException(404, "predictions.csv not found")
    df = pd.read_csv(PRED_PATH).sort_values("prediction", ascending=False)
    if level:
        df = df[df["level"] == level.upper()]
    return clean({"count": int(len(df)), "events": df.head(max(1, min(limit, 5000))).to_dict("records")})


@app.post("/api/predict")
def predict(features: dict):
    """Score one event. Keys are model input names; anything missing counts as unknown."""
    if not isinstance(features, dict):
        raise HTTPException(422, "Expected a JSON object of ESA model features.")
    row = pd.DataFrame([features])
    coverage_values, counts = input_quality(row)
    coverage = float(coverage_values[0])
    reliable = coverage >= 0.8
    # Do not expose an imputer-driven estimate as an operational risk decision.
    if not reliable:
        return {
            "prediction": None,
            "level": "UNASSESSED",
            "action": "Obtain a complete, validated conjunction data message",
            "inputs_supplied": int(counts[0]),
            "inputs_total": len(FEATURES),
            "coverage": coverage,
            "reliable": False,
            "note": "Prediction withheld: fewer than 80% of model inputs are valid. Supply a complete ESA-format CDM; orbit elements alone are insufficient.",
        }
    pred = float(predict_frame(row)[0])
    level = level_for(pred)
    return clean({
        "prediction": pred,
        "level": level,
        "action": ACTIONS[level],
        "inputs_supplied": int(counts[0]),
        "inputs_total": len(FEATURES),
        "coverage": coverage,
        "reliable": True,
        "note": "Model output is a research decision-support estimate, not a validated collision probability or flight command.",
    })


@app.post("/api/score-csv")
async def score_csv(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the CSV file: {exc}") from exc
    data, actual, notes = prepare_events(df)
    t0 = time.perf_counter()
    pred = predict_frame(data)
    ms = (time.perf_counter() - t0) * 1000
    row_coverages, row_counts = input_quality(data)
    coverage = float(np.mean(row_coverages)) if len(row_coverages) else 0.0
    out = []
    for row_index, ((eid, row), p) in enumerate(zip(data.iterrows(), pred)):
        row_coverage = float(row_coverages[row_index])
        reliable = row_coverage >= 0.8
        lvl = level_for(float(p)) if reliable else "UNASSESSED"
        out.append(
            {
                "event_id": eid.item() if hasattr(eid, "item") else eid,
                "prediction": float(p) if reliable else None,
                "level": lvl,
                "action": ACTIONS[lvl] if reliable else "Obtain a complete, validated conjunction data message",
                "input_coverage": row_coverage,
                "inputs_valid": int(row_counts[row_index]),
                "reliable": reliable,
                "current_risk": row["current_risk"],
                "time_to_tca": row["time_to_tca"],
                "n_warnings": row["n_warnings"],
                "actual": actual.loc[eid],
                **row_geometry(row),
            }
        )
    out.sort(key=lambda e: -(e["prediction"] if e["prediction"] is not None else -float("inf")))
    drift = psi(pred[row_coverages >= 0.8]) if np.any(row_coverages >= 0.8) else None
    if drift is not None and drift > 0.2:
        notes.append(f"Predictions differ from the reference set (PSI {drift:.2f}). Check the input data.")
    unreliable_rows = int(np.sum(row_coverages < 0.8))
    if unreliable_rows:
        notes.append(f"{unreliable_rows} event(s) had less than 80% valid model-input coverage; their predictions were withheld and labelled UNASSESSED.")
    levels = pd.Series([e["level"] for e in out]).value_counts().to_dict()
    return clean(
        {
            "events": out,
            "count": len(out),
            "levels": levels,
            "input_coverage": coverage,
            "psi": drift,
            "scoring_ms": round(ms, 1),
            "notes": notes,
        }
    )


@app.get("/api/selftest")
def selftest():
    """Self-monitoring: the model artefact must be unchanged and give the stored answers."""
    checks = []
    t0 = time.perf_counter()
    canary = json.loads(CANARY_PATH.read_text()) if CANARY_PATH.exists() else None
    checks.append(
        {
            "name": "Model file unchanged",
            "status": "ok" if canary and canary["sha256"] == MODEL_SHA else "fail",
            "detail": "Checksum matches the deployed model." if canary and canary["sha256"] == MODEL_SHA
            else "Checksum differs from the one recorded at deploy time.",
        }
    )
    worst = None
    canary_error = None
    if canary:
        try:
            for case in canary["cases"]:
                got = float(predict_frame(pd.DataFrame([case["features"]]))[0])
                err = abs(got - case["expected"])
                worst = err if worst is None else max(worst, err)
        except Exception as exc:  # report an unhealthy model instead of failing the health endpoint
            canary_error = str(exc)
    checks.append(
        {
            "name": "Model gives the recorded answers",
            "status": "ok" if worst is not None and worst < 1e-6 else ("fail" if canary_error else ("warn" if worst is None else "fail")),
            "detail": canary_error or ("No canary cases found." if worst is None else f"Largest difference {worst:.2e} over {len(canary['cases'])} cases."),
        }
    )
    ok_version = TRAINED_SKLEARN is None or TRAINED_SKLEARN == sklearn.__version__
    checks.append(
        {
            "name": "scikit-learn version",
            "status": "ok" if ok_version else "warn",
            "detail": f"Running {sklearn.__version__}; trained with {TRAINED_SKLEARN}.",
        }
    )
    try:
        sample = predict_frame(pd.DataFrame([{}]))
        sample_status = "ok" if -30.5 <= float(sample[0]) <= 0.5 else "fail"
        sample_detail = f"Empty input scored {float(sample[0]):.2f} (valid range is -30 to 0)."
    except Exception as exc:
        sample_status, sample_detail = "fail", str(exc)
    checks.append({"name": "Prediction in valid range", "status": sample_status, "detail": sample_detail})
    return clean({"checks": checks, "ms": round((time.perf_counter() - t0) * 1000, 1)})


# Serve the built front end from the same server when it exists (npm run build).
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if f.is_file() else DIST / "index.html")
