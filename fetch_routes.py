"""Compute routed road distances (OSRM) from every study area to every school and amenity.

Run after fetch_osm.py, on a machine with internet:  python fetch_routes.py
Writes data/route_km.csv. The app uses it automatically; without it, straight-line x 1.28 is used.
The public OSRM demo server is for light use. For heavy use, self-host OSRM.
"""
import csv
import json
import time
import urllib.request
from pathlib import Path

from data import load_data

OSRM = "https://router.project-osrm.org/table/v1/driving/"
CHUNK = 60


def table(src, dst):
    coords = ";".join(f"{lon},{lat}" for lat, lon in src + dst)
    s = ";".join(str(i) for i in range(len(src)))
    d = ";".join(str(len(src) + i) for i in range(len(dst)))
    url = f"{OSRM}{coords}?sources={s}&destinations={d}&annotations=distance"
    req = urllib.request.Request(url, headers={"User-Agent": "EduAccess-Taraz/0.9"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["distances"]


def main():
    districts, schools, amenities = load_data()
    src = list(zip(districts.lat, districts.lon))
    rows = []
    for targets in (schools, amenities):
        pts = list(zip(targets.lat, targets.lon))
        for i in range(0, len(pts), CHUNK):
            part = pts[i:i + CHUNK]
            dist = table(src, part)
            for a, dname in enumerate(districts.district):
                for b, tname in enumerate(targets.name.iloc[i:i + CHUNK]):
                    m = dist[a][b]
                    if m is not None:
                        rows.append([dname, tname, round(m / 1000, 3)])
            time.sleep(1)
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    with open(out / "route_km.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["district", "target", "km"])
        w.writerows(rows)
    print(f"route_km.csv: {len(rows)} pairs")


if __name__ == "__main__":
    main()
