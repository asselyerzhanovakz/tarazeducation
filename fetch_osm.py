"""Download real Taraz schools, amenities and bus stops from OpenStreetMap into data/*.csv.

Run once on a machine with internet:  python fetch_osm.py
Then review the CSVs (tier and capacity are heuristics, see columns *_source).
districts.csv is NOT generated: it needs official population by area.
"""
import csv
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

BBOX = "42.80,71.20,42.97,71.50"  # south,west,north,east around Taraz
URL = "https://overpass-api.de/api/interpreter"
OUT = Path(__file__).parent / "data"
DEFAULT_CAPACITY = 900  # used only when OSM has no capacity tag; flagged in capacity_source


def query(body):
    q = f"[out:json][timeout:120];({body});out center tags;"
    req = urllib.request.Request(URL, urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "EduAccess-Taraz/0.4"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["elements"]


def pos(e):
    return (e["lat"], e["lon"]) if "lat" in e else (e["center"]["lat"], e["center"]["lon"])


def name_of(e, fallback):
    t = e.get("tags", {})
    return t.get("name:en") or t.get("name") or t.get("official_name") or fallback


def tier_of(name):
    n = name.lower()
    if re.search(r"\b(nis|nazarbayev|bil|ниш|бил)\b|интеллект|дарын|daryn", n):
        return "top"
    if re.search(r"arai elite|konaev|\u043a\u0435\u043b\u0435\u0448\u0435\u043a|keleshek|gymnasium|lyceum|гимназ|лицей", n):
        return "strong"
    return "regular"


def write(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main():
    schools = []
    for e in query(f'nwr["amenity"="school"]({BBOX});'):
        lat, lon = pos(e)
        t = e.get("tags", {})
        nm = name_of(e, f"School {e['id']}")
        cap = t.get("capacity")
        schools.append([nm, lat, lon, tier_of(nm), int(cap) if cap and cap.isdigit() else DEFAULT_CAPACITY,
                        "osm" if cap and cap.isdigit() else "assumed", "name heuristic"])
    write("schools.csv", ["name", "lat", "lon", "tier", "capacity", "capacity_source", "tier_source"], schools)

    am = []
    for kind, flt in [("library", '["amenity"="library"]'), ("arts centre", '["amenity"="arts_centre"]'),
                      ("community centre", '["amenity"="community_centre"]')]:
        for e in query(f"nwr{flt}({BBOX});"):
            lat, lon = pos(e)
            am.append([name_of(e, f"{kind} {e['id']}"), lat, lon, kind])
    write("amenities.csv", ["name", "lat", "lon", "type"], am)

    stops = []
    for e in query(f'node["highway"="bus_stop"]({BBOX});node["public_transport"="platform"]["bus"="yes"]({BBOX});'):
        stops.append([name_of(e, f"Stop {e['id']}"), e["lat"], e["lon"]])
    write("bus_stops.csv", ["name", "lat", "lon"], stops)
    print("Review the files, then add data/districts.csv (columns: district, lat, lon, pop_k, child_share, is_periphery).")


if __name__ == "__main__":
    main()
