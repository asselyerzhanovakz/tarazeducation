# EduAccess — Taraz research MVP (patched routing integration)

## 1. Run the ETL locally (once, on a computer with internet)

Create and activate a virtual environment, then install the ETL dependencies:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements-etl.txt
python fetch_data.py
```

`fetch_data.py` reads `data/schools_2gis.csv` when present and writes the populated
school, district, amenity and routing datasets into `data/`, including
`data/travel_matrix.csv`.

If you need to include a wider boundary, you can run:

```bash
python fetch_data.py --buffer-m 3000
```

Review the ETL report and generated metadata before treating the data as verified.
Some attributes (for example school capacity, tiers and child-population allocation)
may be assumptions and must be checked against authoritative local sources.

## 2. Commit the generated data to GitHub

Commit the generated files required by the dashboard, especially:

- `data/schools.csv`
- `data/districts.csv`
- `data/amenities.csv`
- `data/travel_matrix.csv`

The supplied `.gitignore` does not ignore `data/` or `*.csv`, so these files are
not excluded by the current ignore rules. Confirm with `git status` before pushing.
Do not commit secrets or credentials.

## 3. Deploy the dashboard

The Streamlit app does not run OSMnx or rebuild the network graphs. It reads the
pre-generated CSV files, so Streamlit Community Cloud only needs the lightweight
dependencies in `requirements.txt`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Routing model and interpretation

- `travel_matrix.csv` supplies `walk_km` from the OSM pedestrian graph and
  `drive_km` from the OSM driving graph.
- If walking distance is within the selected threshold, time is calculated at
  the configured walking speed.
- Beyond that threshold, `drive_km` is used as a road-distance proxy with the
  model's assumed bus speed, access walk and waiting time. This is **not** an
  actual public-transport route or timetable.
- Missing or unreachable matrix values fall back to straight-line distance
  multiplied by 1.28.
- The app supports the older `route_km.csv` format as a fallback, and then the
  straight-line estimate if no routed file is available.
- Special-purpose schools marked `school_kind == "special"` are excluded from
  the general-school accessibility model.

## Important research limitation

This is a screening MVP, not a validated transport or school-placement model.
Verify school locations, ownership, capacity, school tiers, population estimates,
study-area boundaries and amenity completeness before making policy claims.

### 2GIS school inventory

The app now loads `data/schools.csv` when present, otherwise it automatically loads
`data/schools_2gis.csv`. The included 2GIS inventory contains 95 geocoded school
records. Because the 2GIS export does not contain verified student-seat capacity
or academic tier, the loader marks all schools as `regular` and uses an explicit
placeholder capacity of 900 seats per school (`capacity_source` records this
assumption). Replace these values with official school capacities and verified
classification before interpreting 2SFCA results as real-world measurements.
The dashboard defaults to **All schools** so the 95 records are not hidden by the
Top & strong filter.
