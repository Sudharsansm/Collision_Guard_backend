"""Live data feeds. The browser asks this server, which fetches from the public sources and caches the answer.

Sources (all free, no account needed):
  CelesTrak   orbits (GP), object types (SATCAT) and the SOCRATES close-approach list
  NOAA SWPC   Kp index, F10.7 radio flux, solar wind
  NASA NeoWs  near-Earth asteroid close approaches (set NASA_API_KEY for a personal key; DEMO_KEY is rate limited)

Every feed is cached. If a source is down, the last good answer is served and marked stale. Nothing is invented.
"""
from __future__ import annotations

import csv
import io
import os
import time
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

router = APIRouter(prefix="/api/live")

CELESTRAK = "https://celestrak.org"
SWPC = "https://services.swpc.noaa.gov"
NASA = "https://api.nasa.gov/neo/rest/v1/feed"
UA = {"User-Agent": "collision-guard/1.0 (educational; contact via repository)"}

DEBRIS_GROUPS = ["cosmos-1408-debris", "fengyun-1c-debris", "iridium-33-debris", "cosmos-2251-debris"]
GP_GROUPS = {"active", "stations", "starlink", "gps-ops", "galileo", "beidou", "geo", "weather", "science", "debris"}

# seconds a cached answer is served without asking the source again. CelesTrak asks for no more than one update per 2 hours.
TTL = {"gp": 7200, "satcat": 86400, "conj": 14 * 3600, "wx": 60, "neo": 3600}
_cache: dict[str, tuple[float, object]] = {}


async def fetch_text(url: str, params: dict | None = None, timeout: float = 40.0) -> str:
    async with httpx.AsyncClient(timeout=timeout, headers=UA, follow_redirects=True) as c:
        r = await c.get(url, params=params)
        r.raise_for_status()
        return r.text


async def cached(key: str, kind: str, producer):
    """Fresh cache -> serve. Otherwise fetch; on failure serve the stale copy; with nothing at all, 502."""
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < TTL[kind]:
        return hit[1], hit[0], False
    try:
        value = await producer()
    except Exception as err:  # noqa: BLE001 - any upstream failure is handled the same way
        if hit:
            return hit[1], hit[0], True
        raise HTTPException(502, f"The source could not be reached ({type(err).__name__}). Try again later.") from err
    _cache[key] = (now, value)
    return value, now, False


def stamp(resp_headers: dict, fetched: float, stale: bool) -> dict:
    resp_headers["X-Fetched-At"] = datetime.fromtimestamp(fetched, timezone.utc).isoformat()
    resp_headers["X-Stale"] = "1" if stale else "0"
    return resp_headers


# ------------------------------------------------------------------ orbits
def merge_csv(parts: list[str]) -> str:
    """Join CelesTrak CSV bodies into one, keeping a single header and dropping repeated catalogue numbers."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    header = None
    seen: set[str] = set()
    for text in parts:
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            continue
        if header is None:
            header = rows[0]
            w.writerow(header)
        try:
            idx = rows[0].index("NORAD_CAT_ID")
        except ValueError:
            idx = None
        for r in rows[1:]:
            if not r:
                continue
            if idx is not None:
                if r[idx] in seen:
                    continue
                seen.add(r[idx])
            w.writerow(r)
    return out.getvalue()


@router.get("/gp", response_class=PlainTextResponse)
async def gp(groups: str = Query("active,debris")):
    names = [g.strip() for g in groups.split(",") if g.strip()]
    bad = [g for g in names if g not in GP_GROUPS]
    if bad or not names:
        raise HTTPException(400, f"Unknown group. Choose from: {', '.join(sorted(GP_GROUPS))}")
    key = "gp:" + ",".join(sorted(names))

    async def produce():
        wanted: list[str] = []
        for g in names:
            wanted += DEBRIS_GROUPS if g == "debris" else [g]
        parts = []
        for g in wanted:
            try:
                parts.append(await fetch_text(f"{CELESTRAK}/NORAD/elements/gp.php", {"GROUP": g, "FORMAT": "csv"}))
            except Exception:  # noqa: BLE001 - one missing debris group should not lose the rest
                if g in names:  # a group the person asked for by name must work
                    raise
        if not parts:
            raise RuntimeError("no group could be fetched")
        return merge_csv(parts)

    body, t, stale = await cached(key, "gp", produce)
    return PlainTextResponse(body, media_type="text/csv", headers=stamp({}, t, stale))


@router.get("/satcat", response_class=PlainTextResponse)
async def satcat():
    body, t, stale = await cached("satcat", "satcat", lambda: fetch_text(f"{CELESTRAK}/pub/satcat.csv", timeout=90))
    return PlainTextResponse(body, media_type="text/csv", headers=stamp({}, t, stale))


@router.get("/conjunctions", response_class=PlainTextResponse)
async def conjunctions():
    body, t, stale = await cached("conj", "conj", lambda: fetch_text(f"{CELESTRAK}/SOCRATES/sort-maxProb.csv"))
    return PlainTextResponse(body, media_type="text/csv", headers=stamp({}, t, stale))


# ------------------------------------------------------------------ space weather
def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _rows(data) -> list[dict]:
    """SWPC serves either a list of objects or a list of lists whose first row is the header. Accept both."""
    if not data:
        return []
    if isinstance(data[0], dict):
        return data
    head = data[0]
    return [dict(zip(head, r)) for r in data[1:]]


def _ms(t: str) -> int | None:
    try:
        d = datetime.fromisoformat(str(t).replace("Z", "+00:00").replace(" ", "T"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return int(d.timestamp() * 1000)
    except ValueError:
        return None


def build_weather(kp_raw, f107_raw, plasma_raw, mag_raw) -> dict:
    """Daily records in the shape the app already uses, plus the latest solar wind."""
    days: dict[str, dict] = {}
    for r in _rows(kp_raw):
        ms = _ms(r.get("time_tag"))
        kp = _f(r.get("Kp", r.get("kp_index")))
        if ms is None or kp is None:
            continue
        d = datetime.fromtimestamp(ms / 1000, timezone.utc)
        rec = days.setdefault(d.strftime("%Y-%m-%d"), {"kp": [None] * 8, "ap": []})
        rec["kp"][min(7, d.hour // 3)] = kp
        ap = _f(r.get("a_running", r.get("ap")))
        if ap is not None:
            rec["ap"].append(ap)
    flux: dict[str, float] = {}
    for r in _rows(f107_raw):
        ms = _ms(r.get("time_tag"))
        v = _f(r.get("flux", r.get("f107")))
        if ms is not None and v is not None:
            flux[datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")] = v
    out = []
    last_flux = None
    for date in sorted(days):
        rec = days[date]
        last_flux = flux.get(date, last_flux)
        valid = [v for v in rec["kp"] if v is not None]
        out.append(
            {
                "date": date,
                "ms": int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000),
                "kp": [v if v is not None else None for v in rec["kp"]],
                "kpMax": max(valid) if valid else None,
                "ap": sum(rec["ap"]) / len(rec["ap"]) if rec["ap"] else None,
                "f107": last_flux,
                "isn": None,
                "kind": "OBS",
            }
        )
    wind = {}
    # Replacement RTSW feeds include both ACE and DSCOVR records. Prefer the
    # record marked active to avoid mixing spacecraft during provider failover.
    pl_rows = _rows(plasma_raw)
    active_pl = [r for r in pl_rows if r.get("active") in (True, "true", "True", 1, "1")]
    pl = [r for r in (active_pl or pl_rows) if _f(r.get("proton_speed", r.get("speed"))) is not None]
    if pl:
        latest_pl = max(pl, key=lambda r: str(r.get("time_tag", "")))
        wind["speedKms"] = _f(latest_pl.get("proton_speed", latest_pl.get("speed")))
        wind["density"] = _f(latest_pl.get("proton_density", latest_pl.get("density")))
        wind["temperature"] = _f(latest_pl.get("proton_temperature", latest_pl.get("temperature")))
        wind["source"] = latest_pl.get("source")
        wind["at"] = latest_pl.get("time_tag")
    mg_rows = _rows(mag_raw)
    active_mg = [r for r in mg_rows if r.get("active") in (True, "true", "True", 1, "1")]
    mg = [r for r in (active_mg or mg_rows) if _f(r.get("bz_gsm")) is not None]
    if mg:
        latest_mg = max(mg, key=lambda r: str(r.get("time_tag", "")))
        wind["bz"] = _f(latest_mg.get("bz_gsm"))
        wind["bt"] = _f(latest_mg.get("bt"))
        wind["magSource"] = latest_mg.get("source")
        wind["magAt"] = latest_mg.get("time_tag")
    return {"days": out, "wind": wind}


async def _json(path: str):
    async with httpx.AsyncClient(timeout=25, headers=UA) as c:
        r = await c.get(f"{SWPC}{path}")
        r.raise_for_status()
        return r.json()


@router.get("/spaceweather")
async def spaceweather():
    async def produce():
        kp = await _json("/products/noaa-planetary-k-index.json")
        try:
            f107 = await _json("/json/f107_cm_flux.json")
        except Exception:  # noqa: BLE001 - flux is a nice-to-have
            f107 = []
        try:
            plasma = await _json("/json/rtsw/rtsw_wind_1m.json")
            mag = await _json("/json/rtsw/rtsw_mag_1m.json")
        except Exception:  # noqa: BLE001
            plasma, mag = [], []
        return build_weather(kp, f107, plasma, mag)

    body, t, stale = await cached("wx", "wx", produce)
    return {**body, "fetchedAt": t * 1000, "stale": stale}


# ------------------------------------------------------------------ asteroids
def build_asteroids(feed: dict) -> list[dict]:
    out = []
    for day, items in (feed.get("near_earth_objects") or {}).items():
        for a in items:
            ca = (a.get("close_approach_data") or [{}])[0]
            miss = _f((ca.get("miss_distance") or {}).get("kilometers"))
            lunar = _f((ca.get("miss_distance") or {}).get("lunar"))
            vel = _f((ca.get("relative_velocity") or {}).get("kilometers_per_second"))
            dia = (a.get("estimated_diameter") or {}).get("meters") or {}
            lo, hi = _f(dia.get("estimated_diameter_min")), _f(dia.get("estimated_diameter_max"))
            if miss is None:
                continue
            out.append(
                {
                    "id": a.get("id"),
                    "name": str(a.get("name", "")).strip("()"),
                    "date": ca.get("close_approach_date_full") or ca.get("close_approach_date") or day,
                    "epochMs": ca.get("epoch_date_close_approach"),
                    "missKm": miss,
                    "lunar": lunar if lunar is not None else miss / 384400,
                    "velKms": vel,
                    "diameterM": (lo + hi) / 2 if lo is not None and hi is not None else None,
                    "hazardous": bool(a.get("is_potentially_hazardous_asteroid")),
                    "url": a.get("nasa_jpl_url"),
                }
            )
    out.sort(key=lambda a: (a["epochMs"] or 0))
    return out


@router.get("/asteroids")
async def asteroids(days: int = Query(3, ge=1, le=7)):
    async def produce():
        start = datetime.now(timezone.utc).date()
        params = {"start_date": start.isoformat(), "end_date": (start + timedelta(days=days - 1)).isoformat(), "api_key": os.environ.get("NASA_API_KEY", "DEMO_KEY")}
        async with httpx.AsyncClient(timeout=30, headers=UA) as c:
            r = await c.get(NASA, params=params)
            r.raise_for_status()
            return build_asteroids(r.json())

    body, t, stale = await cached(f"neo:{days}", "neo", produce)
    return {"items": body, "fetchedAt": t * 1000, "stale": stale}


@router.get("/status")
def status():
    now = time.time()
    return {k: {"ageS": round(now - v[0])} for k, v in _cache.items()}
