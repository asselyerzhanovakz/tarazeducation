"""
fetch_data.py - one-off data builder for EduAccess Taraz.

Run ONCE on a machine with internet access (takes a few minutes):

    python fetch_data.py                 # build everything
    python fetch_data.py --buffer-m 3000 # also include outskirts just outside the admin boundary

What it does
------------
1. Downloads the Taraz boundary from OpenStreetMap (osmnx geocoder).
2. Downloads schools (amenity=school) and extra-education / leisure facilities
   (library, community_centre, sports_centre).
   OSM covers only part of Taraz's schools, so data/schools_2gis.csv (95 city
   schools from 2GIS, with coordinates) is merged in: schools already in OSM are
   enriched, missing ones are added, anything outside the boundary is dropped.
   The decisions are written to data/schools_merge_report.csv. Use --no-2gis to skip.
3. Downloads residential buildings (apartments / residential / house), computes
   their floor area, assigns each building to the nearest study-area anchor
   (microdistrict) and distributes the city's child population
   (TOTAL_CHILDREN = 94,150) proportionally to floor area.
4. Builds a walking graph and a driving graph (used as a proxy for buses) and
   computes network distances (km) from every study area to every school/facility.
5. Writes everything to data/ so that app.py only READS files:

    data/city_boundary.geojson
    data/schools.csv / schools.geojson
    data/amenities.csv / amenities.geojson
    data/districts.csv              (columns compatible with data.py)
    data/residential_buildings.geojson   (for map / audit)
    data/travel_matrix.csv          (district, target, kind, walk_km, drive_km, snap_m)
    data/meta.json                  (run date, library versions, counts, assumptions)

Why walk_km and drive_km are stored separately
----------------------------------------------
The dashboard sliders (walk threshold, bus speed) change the *time*, not the route.
So the expensive part (shortest paths) is done once here, and app.py only turns
kilometres into minutes: walk if walk_km <= threshold, otherwise
access walk + wait + drive_km / bus speed.

Everything that is an assumption (child distribution, building levels, school tier,
school capacity) is marked as such in the output files and in meta.json.
"""
from __future__ import annotations

import argparse
import math
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon

# --------------------------------------------------------------------------- #
# Configuration - edit here, not in the code below
# --------------------------------------------------------------------------- #
PLACE_QUERIES = [
    "Taraz, Jambyl Region, Kazakhstan",
    "Taraz, Kazakhstan",
]
TOTAL_CHILDREN = 94_150          # city-wide school-age children, as provided
CHILD_SHARE = 0.33               # ASSUMED; only used to fill pop_k/child_share columns for data.py
DEFAULT_CAPACITY = 900           # used ONLY when OSM has no capacity tag (flagged "assumed")

# Supplementary school list (2GIS). Columns: gis_id,name,gis_category,rating,reviews,address,lat,lon
SCHOOLS_2GIS_FILE = "schools_2gis.csv"
MATCH_RADIUS_M = 120             # a 2GIS point this close to an OSM school = the same school
MATCH_NUMBER_RADIUS_M = 500      # ... or this close AND the school number (№12) is the same

# Residential building types and an assumed number of storeys when OSM has no
# building:levels tag. These are ASSUMPTIONS - replace with local knowledge.
BUILDING_TAGS = {"building": ["apartments", "residential", "house"]}
DEFAULT_LEVELS = {"apartments": 5, "residential": 2, "house": 1}

# Extra-education / leisure facilities requested for the accessibility score.
AMENITY_TAGS = {
    "library": {"amenity": "library"},
    "community centre": {"amenity": "community_centre"},
    "sports centre": {"leisure": "sports_centre"},
}

# Study-area anchors (microdistricts). Every residential building is assigned to the
# NEAREST anchor (a Voronoi partition). Coordinates are approximate seed values:
# replace them by creating data/district_anchors.csv with the same four columns
# (district, lat, lon, is_periphery) after you have checked them on a map.
DISTRICT_ANCHORS = [
    ("Sholdala", 42.8455, 71.2980, True),
    ("Kumshagal", 42.8620, 71.3350, True),
    ("Sakhposelok", 42.9210, 71.4350, True),
    ("Baiterek (13)", 42.8850, 71.3320, True),
    ("Uly Dala (15)", 42.8805, 71.3210, True),
    ("Karasu (5)", 42.8935, 71.3520, False),
    ("Solnechny", 42.8840, 71.3440, False),
    ("Center-North", 42.9080, 71.3850, False),
    ("Akbulak (1)", 42.8975, 71.3680, False),
    ("Center", 42.9000, 71.3770, False),
    ("Saltanat (4)", 42.8955, 71.3590, False),
    ("Astana (12)", 42.8910, 71.3450, False),
    ("Talas (3)", 42.8920, 71.3630, False),
    ("Zhailau (6)", 42.8890, 71.3560, False),
    ("Samal (7)", 42.8870, 71.3610, False),
]

_HERE = Path(__file__).resolve().parent
OUT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"   # works from repo root or scripts/
ox.settings.use_cache = True      # raw Overpass responses are cached in ./cache
ox.settings.log_console = False


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[fetch_data] {msg}", flush=True)


def col(gdf: gpd.GeoDataFrame, name: str) -> pd.Series:
    """Return a column or an all-NaN series if OSM has no such tag in this area."""
    return gdf[name] if name in gdf.columns else pd.Series(np.nan, index=gdf.index)


def best_name(gdf: gpd.GeoDataFrame, fallback: str) -> pd.Series:
    """English name > local name > official name > 'fallback <osm id>'."""
    n = col(gdf, "name:en").fillna(col(gdf, "name")).fillna(col(gdf, "official_name"))
    ids = [f"{fallback} {i[1]}" if isinstance(i, tuple) else f"{fallback} {i}" for i in gdf.index]
    return n.fillna(pd.Series(ids, index=gdf.index))


def tier_of(name: str) -> str:
    """HEURISTIC school tier from the name. top = NIS/BIL/boarding, strong = gymnasium/lyceum.
    OSM has no quality data, so review data/schools.csv by hand (column tier_source)."""
    n = name.lower()
    if re.search(r"\b(nis|nazarbayev|bil)\b|ниш|бил|интеллект|daryn|дарын", n):
        return "top"
    if re.search(r"arai elite|konaev|keleshek|келешек|gymnasium|lyceum|гимназ|лицей|одарен", n):
        return "strong"
    return "regular"


def representative_points(gdf: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """Point for each feature (polygon centroid in a metric CRS, then back to WGS84)."""
    metric = gdf.estimate_utm_crs()
    return gdf.to_crs(metric).geometry.centroid.to_crs(4326)


def get_boundary(buffer_m: float) -> tuple[gpd.GeoDataFrame, Polygon | MultiPolygon]:
    """Geocode the city polygon; optionally buffer it so edge settlements are included."""
    last_err = None
    for q in PLACE_QUERIES:
        try:
            gdf = ox.geocode_to_gdf(q)
            geom = gdf.geometry.iloc[0]
            if isinstance(geom, (Polygon, MultiPolygon)):
                log(f"boundary found for '{q}'")
                break
            last_err = f"'{q}' returned {geom.geom_type}, not a polygon"
        except Exception as e:  # noqa: BLE001 - geocoder raises various errors
            last_err = f"'{q}': {e}"
    else:
        sys.exit(f"Could not get a city polygon. Last error: {last_err}")
    if buffer_m > 0:
        metric = gdf.estimate_utm_crs()
        gdf = gpd.GeoDataFrame(geometry=gdf.to_crs(metric).buffer(buffer_m).to_crs(4326), crs=4326)
        log(f"boundary buffered by {buffer_m:.0f} m")
    return gdf, gdf.geometry.iloc[0]


def features(poly, tags: dict) -> gpd.GeoDataFrame:
    try:
        return ox.features_from_polygon(poly, tags)
    except Exception as e:  # osmnx raises InsufficientResponseError if nothing matches
        log(f"no features for {tags}: {e}")
        return gpd.GeoDataFrame(geometry=[], crs=4326)


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """OSM often maps one school as both a node and a building polygon (~same place)."""
    key = df.name.str.lower() + "|" + df.lat.round(3).astype(str) + "|" + df.lon.round(3).astype(str)
    return df.loc[~key.duplicated()].reset_index(drop=True)


def save_points(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(OUT / f"{stem}.csv", index=False)
    gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326).to_file(
        OUT / f"{stem}.geojson", driver="GeoJSON")
    log(f"{stem}: {len(df)} rows")


# --------------------------------------------------------------------------- #
# 1. Schools and amenities
# --------------------------------------------------------------------------- #
def fetch_schools(poly) -> pd.DataFrame:
    g = features(poly, {"amenity": "school"})
    if g.empty:
        sys.exit("No schools returned by OSM for this polygon.")
    pts = representative_points(g)
    cap = pd.to_numeric(col(g, "capacity"), errors="coerce")
    names = best_name(g, "School")
    df = pd.DataFrame({
        "name": names.values,
        "lat": pts.y.values,
        "lon": pts.x.values,
        "tier": [tier_of(n) for n in names],
        "capacity": cap.fillna(DEFAULT_CAPACITY).astype(int).values,
        "shifts": 1,                                              # set 2 where a school runs two shifts
        "capacity_source": np.where(cap.notna(), "osm", "assumed"),
        "tier_source": "name heuristic",
        "osm_id": [f"{i[0]}/{i[1]}" for i in g.index],
    })
    return dedupe(df)


TIER_RANK = {"regular": 0, "strong": 1, "top": 2}
SCHOOL_COLS = ["name", "lat", "lon", "tier", "capacity", "shifts", "capacity_source", "tier_source", "osm_id",
               "source", "gis_id", "ownership", "school_kind", "address", "gis_rating", "gis_reviews"]


def school_number(name: str) -> str | None:
    """School number from a Russian name: 'Средняя школа №12 им. ...' -> '12'."""
    m = re.search(r"№\s*(\d+)", name)
    return m.group(1) if m else None


def with_school_cols(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Give the OSM table the same columns as the merged table."""
    df = df.copy()
    for c, v in {"source": source, "gis_id": "", "ownership": "unknown", "school_kind": "general",
                 "address": "", "gis_rating": np.nan, "gis_reviews": np.nan}.items():
        if c not in df.columns:
            df[c] = v
    return df[SCHOOL_COLS]


def add_2gis_schools(osm: pd.DataFrame, poly) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge data/schools_2gis.csv into the OSM school table.

    * outside the city boundary           -> dropped (listed in the report)
    * same place as an OSM school         -> OSM row kept, enriched with 2GIS fields
    * not in OSM                          -> added; capacity = DEFAULT_CAPACITY, flagged "assumed"
    Matching is one-to-one (nearest pairs first) so two schools in one building are not merged.
    """
    osm = with_school_cols(osm, "osm")
    f = OUT / SCHOOLS_2GIS_FILE
    if not f.exists():
        log(f"{f.name} not found - using OSM schools only")
        return osm, pd.DataFrame()
    gis = pd.read_csv(f, dtype={"gis_id": str}).fillna({"address": ""})
    need = {"gis_id", "name", "lat", "lon"}
    if need - set(gis.columns):
        sys.exit(f"{f.name} needs columns {sorted(need)}")
    gis = gis.drop_duplicates("gis_id").reset_index(drop=True)

    # covers() includes points exactly on the boundary; within() excludes them.
    inside = gpd.GeoSeries(gpd.points_from_xy(gis.lon, gis.lat), crs=4326).apply(poly.covers).to_numpy()
    report = pd.DataFrame({"gis_id": gis.gis_id, "name": gis.name, "status": np.where(inside, "", "outside_boundary"),
                           "osm_id": "", "match_dist_m": np.nan})
    g = gis[inside]

    # nearest-pair matching in a metric CRS
    metric = gpd.GeoSeries(gpd.points_from_xy(osm.lon, osm.lat), crs=4326).estimate_utm_crs()
    def xy(df):
        p = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs=4326).to_crs(metric)
        return np.c_[p.x.to_numpy(), p.y.to_numpy()]
    oxy, gxy = xy(osm), xy(g)
    tree = cKDTree(oxy)
    # Match by an explicit school number (№12), never by arbitrary digits
    # such as street numbers, years, or names like "125 International School".
    osm_school_nums = [school_number(n) for n in osm.name]
    osm_nums = [{num} if num else set() for num in osm_school_nums]
    gis_school_nums = g["name"].map(school_number)
    gis_num_counts = gis_school_nums.dropna().value_counts()
    osm_num_counts = pd.Series(osm_school_nums).dropna().value_counts()
    cands = []
    for k, (gi, row) in enumerate(g.iterrows()):
        num = school_number(row["name"])
        for oi in tree.query_ball_point(gxy[k], MATCH_NUMBER_RADIUS_M):
            d = math.dist(gxy[k], oxy[oi])
            # Number-based fallback is safe only when that number is unique
            # in both datasets. Duplicate numbers (e.g. two №27 schools) must
            # be matched by proximity only and reviewed in the merge report.
            unique_number_match = (
                num
                and gis_num_counts.get(num, 0) == 1
                and osm_num_counts.get(num, 0) == 1
                and num in osm_nums[oi]
            )
            if d <= MATCH_RADIUS_M or unique_number_match:
                cands.append((d, gi, oi))
    cands.sort()
    pair, used_o = {}, set()
    for d, gi, oi in cands:
        if gi not in pair and oi not in used_o:
            pair[gi] = (oi, d)
            used_o.add(oi)

    new_rows = []
    for gi, row in g.iterrows():
        cat = str(row.get("gis_category", ""))
        own = "private" if "Частн" in cat else "unknown"
        kind = "special" if "специальн" in row["name"].lower() else "general"
        if gi in pair:
            oi, d = pair[gi]
            osm.iloc[oi, osm.columns.get_loc("gis_id")] = row.gis_id
            osm.iloc[oi, osm.columns.get_loc("ownership")] = own
            osm.iloc[oi, osm.columns.get_loc("school_kind")] = kind
            osm.iloc[oi, osm.columns.get_loc("address")] = row.address
            osm.iloc[oi, osm.columns.get_loc("gis_rating")] = row.get("rating", np.nan)
            osm.iloc[oi, osm.columns.get_loc("gis_reviews")] = row.get("reviews", np.nan)
            osm.iloc[oi, osm.columns.get_loc("source")] = "osm+2gis"
            t = tier_of(row["name"])
            if TIER_RANK[t] > TIER_RANK[osm.iloc[oi]["tier"]]:
                osm.iloc[oi, osm.columns.get_loc("tier")] = t
                osm.iloc[oi, osm.columns.get_loc("tier_source")] = "name heuristic (2gis name)"
            report.loc[gi, ["status", "osm_id", "match_dist_m"]] = ["matched_osm", osm.iloc[oi]["osm_id"], round(d)]
        else:
            new_rows.append({
                "name": row["name"], "lat": row.lat, "lon": row.lon, "tier": tier_of(row["name"]),
                "capacity": DEFAULT_CAPACITY, "shifts": 1, "capacity_source": "assumed",
                "tier_source": "name heuristic", "osm_id": "", "source": "2gis", "gis_id": row.gis_id,
                "ownership": own, "school_kind": kind, "address": row.address,
                "gis_rating": row.get("rating", np.nan), "gis_reviews": row.get("reviews", np.nan)})
            report.loc[gi, "status"] = "added"
    out = pd.concat([osm, pd.DataFrame(new_rows, columns=SCHOOL_COLS)], ignore_index=True)
    s = report.status.value_counts().to_dict()
    log(f"2GIS merge: {s}  ->  {len(osm)} OSM + {len(new_rows)} added = {len(out)} schools")
    return out, report


def fetch_amenities(poly) -> pd.DataFrame:
    frames = []
    for kind, tags in AMENITY_TAGS.items():
        g = features(poly, tags)
        if g.empty:
            continue
        pts = representative_points(g)
        frames.append(pd.DataFrame({
            "name": best_name(g, kind.capitalize()).values,
            "lat": pts.y.values, "lon": pts.x.values, "type": kind,
            "osm_id": [f"{i[0]}/{i[1]}" for i in g.index],
        }))
    if not frames:
        sys.exit("No amenities returned by OSM.")
    return dedupe(pd.concat(frames, ignore_index=True))


# --------------------------------------------------------------------------- #
# 2. Residential buildings -> study-area population
# --------------------------------------------------------------------------- #
def load_anchors() -> pd.DataFrame:
    f = OUT / "district_anchors.csv"
    if f.exists():
        a = pd.read_csv(f)
        need = {"district", "lat", "lon", "is_periphery"}
        if need - set(a.columns):
            sys.exit(f"{f.name} needs columns {sorted(need)}")
        log(f"using {f.name} ({len(a)} anchors)")
        return a
    return pd.DataFrame(DISTRICT_ANCHORS, columns=["district", "lat", "lon", "is_periphery"])


def fetch_buildings(poly) -> gpd.GeoDataFrame:
    """Residential building polygons with an estimated floor area (m2)."""
    g = features(poly, BUILDING_TAGS)
    g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if g.empty:
        sys.exit("No residential buildings returned by OSM.")
    metric = g.estimate_utm_crs()
    g = g.to_crs(metric)
    footprint = g.geometry.area
    levels = pd.to_numeric(col(g, "building:levels"), errors="coerce")
    assumed = g["building"].map(DEFAULT_LEVELS)
    levels = levels.where(levels.between(1, 40), assumed).fillna(1)   # ignore absurd tags
    g["footprint_m2"] = footprint
    g["levels"] = levels
    g["levels_source"] = np.where(pd.to_numeric(col(g, "building:levels"), errors="coerce").between(1, 40),
                                  "osm", "assumed")
    g["floor_area_m2"] = footprint * levels
    g = g[g.floor_area_m2 > 20].copy()                                      # drop sheds / mapping noise
    log(f"residential buildings: {len(g)}, total floor area {g.floor_area_m2.sum()/1e6:.2f} km2")
    return g


def build_districts(buildings: gpd.GeoDataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """Assign buildings to the nearest anchor, split TOTAL_CHILDREN by floor area."""
    metric = buildings.crs
    anch = gpd.GeoDataFrame(anchors.copy(), geometry=gpd.points_from_xy(anchors.lon, anchors.lat), crs=4326).to_crs(metric)
    cent = buildings.geometry.centroid
    tree = cKDTree(np.c_[anch.geometry.x, anch.geometry.y])
    dist, idx = tree.query(np.c_[cent.x, cent.y])
    buildings["district"] = anchors.district.values[idx]
    buildings["dist_to_anchor_m"] = dist

    rows = []
    total_area = buildings.floor_area_m2.sum()
    for i, a in anchors.reset_index(drop=True).iterrows():
        b = buildings[buildings.district == a.district]
        if b.empty:
            log(f"WARNING: no buildings assigned to {a.district} - check its anchor coordinates")
            continue
        w = b.floor_area_m2.to_numpy()
        cx, cy = np.average(b.geometry.centroid.x, weights=w), np.average(b.geometry.centroid.y, weights=w)
        lon, lat = gpd.GeoSeries(gpd.points_from_xy([cx], [cy]), crs=metric).to_crs(4326).iloc[0].coords[0]
        children = TOTAL_CHILDREN * w.sum() / total_area
        rows.append({
            "district": a.district,
            "lat": lat, "lon": lon,                              # population-weighted centroid, not the anchor
            "pop_k": children / CHILD_SHARE / 1000,              # derived, so that data.py reproduces `children`
            "child_share": CHILD_SHARE,
            "is_periphery": bool(a.is_periphery),
            "children": round(children),
            "buildings": len(b),
            "floor_area_km2": round(w.sum() / 1e6, 3),
            "pop_method": "children split by residential floor area (levels partly assumed)",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Network distances
# --------------------------------------------------------------------------- #
def build_graph(poly, network_type: str):
    """Download, keep the largest connected component, project to a metric CRS."""
    log(f"downloading '{network_type}' graph ...")
    G = ox.graph_from_polygon(poly, network_type=network_type, simplify=True)
    G = ox.truncate.largest_component(G, strongly=True)   # avoid unreachable islands
    G = ox.project_graph(G)
    log(f"  {network_type}: {len(G.nodes)} nodes, {len(G.edges)} edges")
    return G


def snap(G, lons, lats):
    """Nearest graph node for WGS84 points. Returns (nodes, snap distance in m)."""
    pts = gpd.GeoSeries(gpd.points_from_xy(lons, lats), crs=4326).to_crs(G.graph["crs"])
    nodes, d = ox.distance.nearest_nodes(G, pts.x.to_numpy(), pts.y.to_numpy(), return_dist=True)
    return np.asarray(nodes), np.asarray(d)


def distance_matrix(districts: pd.DataFrame, targets: pd.DataFrame, G) -> tuple[np.ndarray, np.ndarray]:
    """Shortest path length (km) from each district to each target. NaN if unreachable.
    One Dijkstra per district (not per pair) - 15 runs instead of 15 x ~150."""
    o_nodes, _ = snap(G, districts.lon, districts.lat)
    t_nodes, t_snap = snap(G, targets.lon, targets.lat)
    out = np.full((len(districts), len(targets)), np.nan)
    for i, o in enumerate(o_nodes):
        lengths = nx.single_source_dijkstra_path_length(G, int(o), weight="length")
        out[i] = [lengths.get(int(t), np.nan) / 1000 for t in t_nodes]
    return out, t_snap


def build_travel_matrix(districts, schools, amenities, poly) -> pd.DataFrame:
    targets = pd.concat([
        schools[["name", "lat", "lon"]].assign(kind="school"),
        amenities[["name", "lat", "lon"]].assign(kind="amenity"),
    ], ignore_index=True)

    Gw = build_graph(poly, "walk")
    walk, snap_m = distance_matrix(districts, targets, Gw)
    del Gw
    # "drive" is a proxy for bus routes: no public-transport geometry in OSM Taraz is assumed.
    Gd = build_graph(poly, "drive")
    drive, _ = distance_matrix(districts, targets, Gd)
    del Gd

    rows = []
    for i, d in enumerate(districts.district):
        for j, t in targets.iterrows():
            rows.append((d, t["name"], t["kind"], walk[i, j], drive[i, j], snap_m[j]))
    m = pd.DataFrame(rows, columns=["district", "target", "kind", "walk_km", "drive_km", "snap_m"]).round(3)
    miss = m[["walk_km", "drive_km"]].isna().mean().round(3).to_dict()
    log(f"travel matrix: {len(m)} pairs, share unreachable {miss}")
    far = (m.snap_m > 300).sum()
    if far:
        log(f"WARNING: {far} district-target pairs have a target >300 m from the nearest road node")
    return m


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buffer-m", type=float, default=0, help="buffer the city boundary (metres)")
    ap.add_argument("--no-2gis", action="store_true", help="use OSM schools only (skip data/schools_2gis.csv)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    boundary_gdf, poly = get_boundary(args.buffer_m)
    boundary_gdf.to_file(OUT / "city_boundary.geojson", driver="GeoJSON")

    schools = fetch_schools(poly)
    n_osm = len(schools)
    if args.no_2gis:
        schools, report = with_school_cols(schools, "osm"), pd.DataFrame()
    else:
        schools, report = add_2gis_schools(schools, poly)
    if not report.empty:
        report.to_csv(OUT / "schools_merge_report.csv", index=False)
    amenities = fetch_amenities(poly)
    save_points(schools, "schools")
    save_points(amenities, "amenities")

    buildings = fetch_buildings(poly)
    districts = build_districts(buildings, load_anchors())
    districts.to_csv(OUT / "districts.csv", index=False)
    log(f"districts: {len(districts)} rows, children total {districts.children.sum():,}")

    keep = ["district", "building", "levels", "levels_source", "floor_area_m2", "geometry"]
    buildings[keep].to_crs(4326).to_file(OUT / "residential_buildings.geojson", driver="GeoJSON")

    matrix = build_travel_matrix(districts, schools, amenities, poly)
    matrix.to_csv(OUT / "travel_matrix.csv", index=False)

    meta = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "osmnx": ox.__version__,
        "counts": {"schools": len(schools), "schools_osm": n_osm, "schools_2gis_added": int((schools.source == "2gis").sum()), "amenities": len(amenities),
                   "buildings": len(buildings), "districts": len(districts)},
        "assumptions": {
            "total_children": TOTAL_CHILDREN,
            "default_levels": DEFAULT_LEVELS,
            "default_school_capacity": DEFAULT_CAPACITY,
            "school_tier": "name heuristic - verify manually",
            "schools_2gis": "2GIS list merged; capacity NOT available from 2GIS -> default_school_capacity, flagged 'assumed'",
            "drive_graph_as_bus_proxy": True,
            "district_anchors": "approximate; override with data/district_anchors.csv",
        },
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log("done. Next: review data/*.csv, then run the dashboard.")


if __name__ == "__main__":
    main()