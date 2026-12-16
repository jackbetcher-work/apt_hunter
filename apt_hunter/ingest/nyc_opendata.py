"""Official NYC Open Data (Socrata) building-health checks: HPD violations, bedbugs, and 311."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from .alerts import split_house_and_street

HPD_VIOLATIONS_URL = "https://data.cityofnewyork.us/resource/wvxf-dwi5.json"
HPD_BEDBUGS_URL = "https://data.cityofnewyork.us/resource/wz6d-d3jb.json"
NYC_311_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"


def _soql_escape(value: str) -> str:
    return value.replace("'", "''")


def _get_json(url: str, params: dict[str, Any], app_token: str | None = None, timeout: int = 12) -> list[dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if app_token:
        headers["X-App-Token"] = app_token
    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


def check_building(
    address: str,
    borough: str = "",
    *,
    app_token: str | None = None,
) -> dict[str, Any]:
    """Query NYC Open Data for open HPD violations, HPD bedbug filings, and 12-month 311 complaints."""
    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    house, street = split_house_and_street(address)
    if not house or not street:
        return {
            "status": "skipped",
            "reason": f"Could not split house number and street from '{address}'",
            "checked_at": checked_at,
        }

    esc_house = _soql_escape(house)
    esc_street = _soql_escape(street)
    boro_upper = borough.strip().upper()
    esc_boro = _soql_escape(boro_upper)
    cutoff_311 = (datetime.now(timezone.utc) - timedelta(days=365)).strftime("%Y-%m-%dT00:00:00")
    errors: list[str] = []

    # 1. HPD Housing Maintenance Code Violations (wvxf-dwi5)
    hpd_summary: dict[str, Any] = {}
    try:
        where = f"housenumber='{esc_house}' AND upper(streetname)='{esc_street}'"
        if esc_boro:
            where += f" AND upper(boro)='{esc_boro}'"
        rows = _get_json(
            HPD_VIOLATIONS_URL,
            {
                "$select": "class,violationstatus,rentimpairing,inspectiondate,novdescription",
                "$where": where,
                "$order": "inspectiondate DESC",
                "$limit": 500,
            },
            app_token=app_token,
        )
        open_rows = [r for r in rows if str(r.get("violationstatus", "")).lower() == "open"]
        by_class = Counter(str(r.get("class", "")).upper() for r in open_rows)
        rent_impairing = sum(1 for r in open_rows if str(r.get("rentimpairing", "")).upper() == "Y")
        hpd_summary = {
            "total_records_fetched": len(rows),
            "total_open": len(open_rows),
            "open_class_a": by_class.get("A", 0),
            "open_class_b": by_class.get("B", 0),
            "open_class_c": by_class.get("C", 0),
            "open_rent_impairing": rent_impairing,
            "sample_open_descriptions": [
                {
                    "class": r.get("class"),
                    "date": str(r.get("inspectiondate", ""))[:10],
                    "description": str(r.get("novdescription", ""))[:160],
                }
                for r in open_rows[:3]
            ],
        }
    except Exception as exc:
        errors.append(f"hpd_violations: {exc}")

    # 2. HPD Bedbug Reporting (wz6d-d3jb)
    bedbug_summary: dict[str, Any] = {}
    try:
        where = f"house_number='{esc_house}' AND upper(street_name)='{esc_street}'"
        if esc_boro:
            where += f" AND upper(borough)='{esc_boro}'"
        rows = _get_json(
            HPD_BEDBUGS_URL,
            {
                "$select": "filing_date,filing_period_start_date,filling_period_end_date,of_dwelling_units,infested_dwelling_unit_count,eradicated_unit_count,re_infested_dwelling_unit",
                "$where": where,
                "$order": "filing_date DESC",
                "$limit": 5,
            },
            app_token=app_token,
        )
        latest = rows[0] if rows else {}
        def _as_int(v: Any) -> int:
            try:
                return int(float(v))
            except (TypeError, ValueError):
                return 0
        recent_infested = sum(_as_int(r.get("infested_dwelling_unit_count")) for r in rows[:3])
        bedbug_summary = {
            "filings_found": len(rows),
            "latest_filing_date": str(latest.get("filing_date", ""))[:10] if latest else "",
            "latest_infested_units": _as_int(latest.get("infested_dwelling_unit_count")) if latest else 0,
            "latest_dwelling_units": _as_int(latest.get("of_dwelling_units")) if latest else 0,
            "recent_infested_units": recent_infested,
        }
    except Exception as exc:
        errors.append(f"hpd_bedbugs: {exc}")

    # 3. NYC 311 Service Requests - last 12 months (erm2-nwe9)
    c311_summary: dict[str, Any] = {}
    try:
        full_addr = _soql_escape(f"{house} {street}")
        where = f"upper(incident_address)='{full_addr}' AND created_date >= '{cutoff_311}'"
        if esc_boro:
            where += f" AND upper(borough)='{esc_boro}'"
        rows = _get_json(
            NYC_311_URL,
            {
                "$select": "complaint_type,descriptor,created_date",
                "$where": where,
                "$limit": 500,
            },
            app_token=app_token,
        )
        counts = Counter(str(r.get("complaint_type", "Unknown")) for r in rows)
        noise = sum(v for k, v in counts.items() if "noise" in k.lower())
        heat = sum(v for k, v in counts.items() if "heat" in k.lower() or "hot water" in k.lower())
        pest = sum(v for k, v in counts.items() if any(p in k.lower() for p in ("rodent", "unsanitary", "pest", "bed bug")))
        c311_summary = {
            "total_12m": len(rows),
            "noise_count_12m": noise,
            "heat_hot_water_12m": heat,
            "pest_or_unsanitary_12m": pest,
            "top_types": counts.most_common(5),
        }
    except Exception as exc:
        errors.append(f"nyc_311: {exc}")

    status = "ok" if (hpd_summary or bedbug_summary or c311_summary) else "error"
    return {
        "status": status,
        "query": {"house": house, "street": street, "borough": boro_upper},
        "checked_at": checked_at,
        "hpd_violations": hpd_summary,
        "hpd_bedbugs": bedbug_summary,
        "nyc_311": c311_summary,
        "errors": errors,
    }
