"""Seed data supplied for the EduAccess Taraz prototype.

IMPORTANT: these are user-provided illustrative inputs, not independently verified
official statistics. Verify every coordinate, capacity, population estimate and
classification before using results for policy or competition claims.
"""
import pandas as pd

DISTRICTS_DATA = [
    ("Sholdala", 42.8455, 71.2980, 15.0, 0.36, True),
    ("Kumshagal", 42.8620, 71.3350, 12.0, 0.35, True),
    ("Sakhposelok", 42.9210, 71.4350, 12.0, 0.33, True),
    ("Baiterek (13)", 42.8850, 71.3320, 22.0, 0.38, True),
    ("Uly Dala (15)", 42.8805, 71.3210, 28.0, 0.40, True),
    ("Karasu (5)", 42.8935, 71.3520, 18.0, 0.31, False),
    ("Solnechny", 42.8840, 71.3440, 18.0, 0.32, False),
    ("Center-North", 42.9080, 71.3850, 15.0, 0.28, False),
    ("Akbulak (1)", 42.8975, 71.3680, 18.0, 0.30, False),
    ("Center", 42.9000, 71.3770, 25.0, 0.27, False),
    ("Saltanat (4)", 42.8955, 71.3590, 20.0, 0.31, False),
    ("Astana (12)", 42.8910, 71.3450, 25.0, 0.34, False),
    ("Talas (3)", 42.8920, 71.3630, 18.0, 0.30, False),
    ("Zhailau (6)", 42.8890, 71.3560, 20.0, 0.31, False),
    ("Samal (7)", 42.8870, 71.3610, 22.0, 0.32, False),
]
SCHOOLS_DATA = [
    ("NIS PhM Taraz", 42.8825, 71.3265, "top", 720),
    ("BIL Taraz", 42.9045, 71.3810, "top", 600),
    ("Daryn Boarding School", 42.8990, 71.3740, "top", 500),
    ("Gymnasium 40", 42.8985, 71.3795, "strong", 1200),
    ("Gymnasium 8", 42.9015, 71.3720, "strong", 1100),
    ("School-Gymnasium 24", 42.8930, 71.3540, "strong", 1300),
    ("School 55", 42.8430, 71.2950, "regular", 900),
    ("School 56", 42.8605, 71.3310, "regular", 850),
    ("School 70", 42.8510, 71.3100, "regular", 1000),
    ("School 23", 42.9195, 71.4320, "regular", 950),
    ("School 18", 42.9060, 71.3910, "regular", 1000),
]
AMENITIES_DATA = [
    ("Regional Library", 42.9005, 71.3760, "library"),
    ("Palace of Schoolchildren", 42.8960, 71.3650, "arts centre"),
    ("City Library 4", 42.8925, 71.3480, "library"),
    ("Children's Creativity Center", 42.9050, 71.3840, "community centre"),
]

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def _read_csv(path):
    # utf-8-sig handles files saved by Excel; fall back to common legacy encodings.
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1251")


def _csv_or(name, default_df, required):
    """Load the canonical CSV, otherwise retain the documented demo fallback."""
    f = DATA_DIR / name
    if not f.exists():
        return default_df
    df = _read_csv(f)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    return df


def _load_schools():
    """Load schools.csv or normalize the raw 2GIS inventory (95 rows in v1.0)."""
    canonical = DATA_DIR / "schools.csv"
    raw_2gis = DATA_DIR / "schools_2gis.csv"

    if canonical.exists():
        schools = _read_csv(canonical)
    elif raw_2gis.exists():
        schools = _read_csv(raw_2gis)
    else:
        return pd.DataFrame(SCHOOLS_DATA, columns=["name", "lat", "lon", "tier", "capacity"])

    # Normalize common column variants without discarding the original 2GIS fields.
    rename = {}
    for col in schools.columns:
        key = str(col).strip().lower()
        if key in {"title", "school", "school_name", "название", "наименование"}:
            rename[col] = "name"
        elif key in {"latitude", "широта"}:
            rename[col] = "lat"
        elif key in {"longitude", "долгота"}:
            rename[col] = "lon"
        elif key in {"seats", "places", "student_capacity", "мощность", "вместимость"}:
            rename[col] = "capacity"
        elif key in {"school_tier", "level", "уровень"}:
            rename[col] = "tier"
    schools = schools.rename(columns=rename)

    required_geo = {"name", "lat", "lon"}
    missing = required_geo - set(schools.columns)
    if missing:
        raise ValueError(
            f"School inventory is missing {sorted(missing)}. "
            "Expected at least name, lat, lon (or equivalent columns)."
        )

    schools["name"] = schools["name"].astype(str).str.strip()
    schools["lat"] = pd.to_numeric(schools["lat"], errors="coerce")
    schools["lon"] = pd.to_numeric(schools["lon"], errors="coerce")
    schools = schools.dropna(subset=["name", "lat", "lon"])
    schools = schools[(schools["lat"].between(-90, 90)) & (schools["lon"].between(-180, 180))]
    schools = schools[schools["name"].ne("")].drop_duplicates(subset=["name", "lat", "lon"])

    # 2GIS inventory does not provide verified academic tiers. Apply only a
    # transparent name-based screening heuristic (same rules as fetch_data.py);
    # these labels are NOT official quality ratings.
    def _tier_from_name(name):
        import re
        n = str(name).lower()
        if re.search(r"\b(nis|nazarbayev|bil)\b|ниш|бил|интеллект|daryn|дарын", n):
            return "top"
        if re.search(r"arai elite|konaev|keleshek|келешек|gymnasium|lyceum|гимназ|лицей|одарен", n):
            return "strong"
        return "regular"

    if "tier" not in schools.columns:
        schools["tier"] = schools["name"].map(_tier_from_name)
        schools["tier_source"] = "name heuristic; verify manually"
    else:
        schools["tier"] = schools["tier"].fillna("regular").astype(str).str.strip().str.lower()
        schools.loc[~schools["tier"].isin(["top", "strong", "regular"]), "tier"] = "regular"

    if "school_kind" not in schools.columns:
        schools["school_kind"] = schools["name"].str.lower().map(
            lambda n: "special" if "специальн" in n or "коррекцион" in n else "general"
        )

    if "capacity" not in schools.columns:
        schools["capacity"] = 900
        schools["capacity_source"] = "assumed_default_900_not_official"
    else:
        schools["capacity"] = pd.to_numeric(schools["capacity"], errors="coerce")
        missing_capacity = schools["capacity"].isna() | (schools["capacity"] <= 0)
        schools.loc[missing_capacity, "capacity"] = 900
        schools["capacity_source"] = "provided_or_assumed_default_900"

    return schools.reset_index(drop=True)


def load_data():
    districts = pd.DataFrame(DISTRICTS_DATA, columns=[
        "district", "lat", "lon", "pop_k", "child_share", "is_periphery"
    ])
    districts = _csv_or("districts.csv", districts,
                        ["district", "lat", "lon", "pop_k", "child_share", "is_periphery"])
    districts["children"] = districts["pop_k"] * 1000 * districts["child_share"]

    schools = _load_schools()
    amenities = pd.DataFrame(AMENITIES_DATA, columns=["name", "lat", "lon", "type"])
    amenities = _csv_or("amenities.csv", amenities, ["name", "lat", "lon", "type"])
    return districts, schools, amenities
