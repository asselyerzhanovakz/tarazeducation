from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from analytics import classify_action, district_times, load_routed, run_scenarios, two_sfca
from data import load_data

st.set_page_config(page_title="EduAccess Taraz", layout="wide")

INK, MUTED, LINE, ACCENT, GREY = "#111111", "#555555", "#E8E8E8", "#1F5FBF", "#C9C9C9"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
:root {{ color-scheme: light; }}
html, body, .stApp, [class*="css"] {{ font-family:'Inter',sans-serif; background:#fff; }}
.stApp :is(p, span, label, li, h1, h2, h3, h4, small, button, a) {{ color:{INK} !important; }}
.stApp [data-testid="stSidebar"] {{ background:#FAFAFA; border-right:1px solid {LINE}; }}
.block-container {{ max-width:1200px; padding-top:4rem; }}
header[data-testid="stHeader"] {{ background:#fff; }}
footer {{ visibility:hidden; }}
.stApp h1 {{ font-size:26px; font-weight:600; letter-spacing:-.02em; margin:0; line-height:1.4; }}
.stApp h3 {{ font-size:15px; font-weight:600; margin:28px 0 8px; }}
.stApp .sub {{ color:{MUTED} !important; font-size:14px; margin:2px 0 22px; }}
.stApp .kpi {{ border-top:1px solid {INK}; padding-top:8px; }}
.stApp .kpi .l {{ color:{MUTED} !important; font-size:13px; }}
.stApp .kpi .v {{ color:{INK} !important; font-size:30px; font-weight:600; letter-spacing:-.02em; }}
.stApp div[data-testid="stCaptionContainer"] * {{ color:{MUTED} !important; font-size:13px; }}
.stApp div[data-testid="stTabs"] [role="tablist"] {{ border-bottom:1px solid {LINE}; gap:24px; }}
.stApp div[data-testid="stTabs"] button {{ padding:8px 0; }}
.stApp div[data-testid="stTabs"] button * {{ color:{MUTED} !important; font-size:15px; }}
.stApp div[data-testid="stTabs"] button[aria-selected="true"] * {{ color:{INK} !important; font-weight:600; }}
.stApp div[data-testid="stMetric"] {{ border-top:1px solid {LINE}; padding-top:8px; }}
.stApp div[data-testid="stMetricLabel"] * {{ color:{MUTED} !important; }}
.stApp div[data-testid="stMetricValue"] * {{ color:{INK} !important; }}
.stApp div[data-testid="stSlider"] [role="slider"] {{ background:{ACCENT} !important; }}
</style>
""", unsafe_allow_html=True)

ZONE_COLORS = {"Central": GREY, "Peripheral": ACCENT}
FLAGS = {
    "Investigate school capacity / new provision": "Provision",
    "Investigate transport connection / school choice": "Transport",
    "Monitor; no automatic intervention": "Monitor",
}


def style(fig, h=460):
    fig.update_layout(template="simple_white", height=h, margin=dict(l=0, r=0, t=10, b=0),
                      font=dict(family="Inter", color=INK, size=12), legend_title_text="",
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(showgrid=True, gridcolor=LINE)
    return fig


@st.cache_data
def scenarios_cached(walk, speed, w_school, sfca_set):
    sub = schools if sfca_set == "All schools" else schools[schools.tier.isin(["top", "strong"])]
    return run_scenarios(districts, schools, amenities, walk, speed, w_school, sub)[0]


districts, schools_all, amenities = load_data()

# Keep the complete inventory visible on the map; exclude special-purpose
# facilities only from the general-school accessibility calculations.
_special_removed = 0
if "school_kind" in schools_all.columns:
    _is_special = schools_all["school_kind"].astype(str).str.strip().str.lower().eq("special")
    _special_removed = int(_is_special.sum())
    schools = schools_all.loc[~_is_special].copy()
else:
    schools = schools_all.copy()

_route_mode = load_routed(Path(__file__).parent / "data" / "travel_matrix.csv")
districts["district"] = districts.district.str.replace("*", "", regex=False).str.strip()

with st.sidebar:
    st.markdown("**Model**")
    walk = st.slider("Walk threshold, km", 0.2, 2.0, 0.8, 0.1)
    speed = st.slider("Bus speed, km/h", 8, 35, 18)
    w_school = st.slider("School weight", 0.0, 1.0, 0.8, 0.05)
    st.caption(f"Amenity weight {1 - w_school:.2f}")
    sfca_set = st.radio("2SFCA schools", ["Top & strong", "All schools"], index=1,
                        help="Top & strong matches the strong-school travel time. "
                             "All schools counts every seat, including local regular schools.")

times = district_times(districts, schools, amenities, walk, speed)
times["district"] = times.district.str.replace("*", "", regex=False).str.strip()
times["composite_min"] = w_school * times.strong_school_min + (1 - w_school) * times.amenity_min
sfca_schools = schools if sfca_set == "All schools" else schools[schools.tier.isin(["top", "strong"])]
access, gini = two_sfca(districts, sfca_schools, walk, speed)
times["access_2sfca"] = access
times["zone"] = times.is_periphery.map({True: "Peripheral", False: "Central"})
times["flag"] = times.apply(classify_action, axis=1).map(FLAGS)


def wavg(df):
    return (df.composite_min * df.children).sum() / df.children.sum()


c_avg, p_avg = wavg(times[~times.is_periphery]), wavg(times[times.is_periphery])

st.markdown("<h1>EduAccess Taraz</h1>", unsafe_allow_html=True)
_real = any((Path(__file__).parent / "data" / f).exists() for f in ("schools.csv", "schools_2gis.csv"))
_school_source = "data/schools.csv" if (Path(__file__).parent / "data" / "schools.csv").exists() else "data/schools_2gis.csv"
_src = (
    f"Spatial accessibility model for Taraz ({len(schools)} schools loaded from {_school_source}). "
    if _real else
    f"Spatial accessibility model for Taraz. Illustrative sample data ({len(schools)} schools). "
)
if _route_mode == "osm_matrix":
    _tt = "Travel times use the OSM pedestrian network for walking and the OSM road network as a transit proxy."
elif _route_mode == "osrm_legacy":
    _tt = "Travel times use OSRM road distances; this is not a public-transport route model."
else:
    _tt = "Travel times estimated from straight-line distance x 1.28."
    if _special_removed:
     _noun = "school" if _special_removed == 1 else "schools"
     _tt += f" Excluded {_special_removed} special-purpose {_noun}."
st.markdown(f'<div class="sub">{_src}{_tt}</div>',
            unsafe_allow_html=True)

kpis = [("Study areas", f"{len(districts)}", "Representative points"),
        ("Schools in inventory", f"{len(schools_all)}", f"{len(schools)} active in model, {_special_removed} excluded" if _real else "Illustrative sample, not city inventory"),
        ("Children, city-wide", f"{districts.children.sum():,.0f}", "Population x child share, all areas"),
        ("Access Gini", f"{gini:.2f}" if pd.notna(gini) else "n/a", "0 = equal, 1 = unequal")]
for col, (l, v, n) in zip(st.columns(4), kpis):
    col.markdown(f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div>'
                 f'<div class="l">{n}</div></div>', unsafe_allow_html=True)
st.write("")

t_over, t_map, t_eq, t_scn, t_meth = st.tabs(["Overview", "Map", "Equity", "Scenarios", "Method"])

with t_over:
    left, right = st.columns([2, 1], gap="large")
    with left:
        st.markdown("### Composite access time, min")
        df = times.sort_values("composite_min", ascending=False)
        fig = px.bar(df, x="composite_min", y="district", orientation="h", color="zone",
                     color_discrete_map=ZONE_COLORS, labels={"composite_min": "", "district": ""})
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 480), width="stretch")
    with right:
        st.markdown("### Center vs periphery")
        st.metric("Center", f"{c_avg:.1f} min")
        st.metric("Periphery", f"{p_avg:.1f} min")
        st.metric("Ratio", f"{p_avg / c_avg:.2f}x")
    st.markdown("### Areas")
    cols = ["district", "zone", "children", "strong_school_min", "any_school_min",
            "amenity_min", "composite_min"]
    if times.flag.nunique() > 1:
        cols.append("flag")
    st.dataframe(
        times.sort_values("composite_min", ascending=False)[cols], hide_index=True,
        width="stretch", height=35 * len(times) + 40,
        column_config={
            "district": "Area", "zone": "Zone",
            "children": st.column_config.NumberColumn("Children", format="localized"),
            "strong_school_min": st.column_config.NumberColumn("Strong school", format="%.1f"),
            "any_school_min": st.column_config.NumberColumn("Any school", format="%.1f"),
            "amenity_min": st.column_config.NumberColumn("Amenity", format="%.1f"),
            "composite_min": st.column_config.NumberColumn("Composite", format="%.1f"),
            "flag": "Flag"})
    st.caption("Minutes to nearest facility. Strong school = top or strong tier. "
               "Composite = school weight x strong school + amenity weight x amenity.")

with t_map:
  selected_layers = st.multiselect(
      "Layer",
      ["Areas", "Schools", "Amenities"],
      default=["Areas", "Schools"],
      label_visibility="collapsed",
  )
  layers = []

  if "Areas" in selected_layers:
    m_areas = times.merge(districts[["district", "lat", "lon"]], on="district")
    m_areas["r"] = 220 + m_areas.composite_min * 12
    m_areas["c"] = m_areas.is_periphery.map(
        lambda p: [31, 95, 191, 85] if p else [150, 150, 150, 85]
    )
    m_areas["label"] = m_areas.district
    m_areas["info"] = m_areas.composite_min.round(1).astype(str) + " min"
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=m_areas,
            get_position="[lon, lat]",
            get_radius="r",
            get_fill_color="c",
            pickable=True,
        )
    )

  if "Schools" in selected_layers:
    m_schools = schools_all.copy()
    m_schools["r"] = 135
           m_schools["c"] = m_schools.tier.map({
            "top": list((220, 38, 38, 230)),
            "strong": list((245, 158, 11, 230)),
            "regular": list((110, 110, 110, 220))
        })
    m_schools["label"] = m_schools.name
    m_schools["info"] = m_schools.tier
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=m_schools,
            get_position="[lon, lat]",
            get_radius="r",
            get_fill_color="c",
            pickable=True,
        )
    )

  if "Amenities" in selected_layers:
    m_amen = amenities.copy()
    m_amen["r"] = 140
    m_amen["c"] = [[35, 160, 85, 220]] * len(m_amen)
    m_amen["label"] = m_amen.name
    m_amen["info"] = m_amen.type
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=m_amen,
            get_position="[lon, lat]",
            get_radius="r",
            get_fill_color="c",
            pickable=True,
        )
    )

  deck = pdk.Deck(
      layers=layers,
      initial_view_state=pdk.ViewState(
          latitude=districts.lat.mean(), longitude=districts.lon.mean(), zoom=11
      ),
      tooltip={"text": "{label}: {info}"},
      map_style="https://cartocdn.com",
  )
  st.pydeck_chart(deck, width="stretch")
  st.caption(
      "Large circles = areas. Dots = schools (red: top, orange: strong, grey:"
      " regular) and amenities (green)."
  )
with t_eq:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(f"### 2SFCA score, {sfca_set.lower()}")
        df = times.sort_values("access_2sfca", ascending=False)
        fig = px.bar(df, x="access_2sfca", y="district", orientation="h", color="zone",
                     color_discrete_map=ZONE_COLORS, labels={"access_2sfca": "", "district": ""})
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 480), width="stretch")
    with b:
        st.markdown(f"### Lorenz curve, Gini {gini:.2f}")
        s = times.sort_values("access_2sfca")
        w, x = s.children.to_numpy(), s.access_2sfca.to_numpy()
        if (w * x).sum() > 0:
            xp = [0] + list(w.cumsum() / w.sum())
            yp = [0] + list((w * x).cumsum() / (w * x).sum())
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dash"),
                            name="Equality")
            fig.add_scatter(x=xp, y=yp, mode="lines", line=dict(color=ACCENT, width=2.5),
                            name="Access")
            fig.update_xaxes(title="Share of children")
            fig.update_yaxes(title="Share of access", showgrid=True, gridcolor=LINE)
            st.plotly_chart(style(fig, 480), width="stretch")
    st.caption("2SFCA = seats per child within a 30 min catchment. With all schools, a periphery area can score high "
           "because its local school has few competing children, even when strong schools are far. "
           "Low Gini means even access, not good access.")

with t_scn:
    sc = scenarios_cached(walk, speed, w_school, sfca_set)
    st.markdown("### Sensitivity")
    st.dataframe(sc, hide_index=True, width="stretch", column_config={
        "code": "Code", "scenario": "Scenario",
        "center_weighted_min": st.column_config.NumberColumn("Center, min", format="%.1f"),
        "periphery_weighted_min": st.column_config.NumberColumn("Periphery, min", format="%.1f"),
        "periphery_center_ratio": st.column_config.NumberColumn("Ratio", format="%.2f"),
        "school_access_gini": st.column_config.NumberColumn("Gini", format="%.3f")})
    long = sc.melt(id_vars="code", value_vars=["center_weighted_min", "periphery_weighted_min"])
    long["Zone"] = long.variable.map({"center_weighted_min": "Central",
                                      "periphery_weighted_min": "Peripheral"})
    fig = px.bar(long, x="code", y="value", color="Zone", barmode="group",
                 color_discrete_map=ZONE_COLORS, labels={"value": "min", "code": ""})
    st.plotly_chart(style(fig, 340), width="stretch")
    st.caption("\"Current\" follows the sidebar. Other rows are fixed alternatives. Parameter sensitivity only, not the effect of building anything.")

with t_meth:
    st.markdown("### Model")
    st.latex(r"R_j = \frac{S_j}{\sum_k P_k W(t_{kj})} \qquad A_i = \sum_j R_j W(t_{ij})")
    if _route_mode == "osm_matrix":
        _dist_desc = (
            "Walking uses shortest paths on the OSM pedestrian graph; beyond the walking "
            "threshold, the OSM driving graph is used as a road-distance proxy for transit, "
            "not as an actual bus route."
        )
        _dist_label, _dist_status = "OSM walk + drive (transit proxy)", "Network routed"
    elif _route_mode == "osrm_legacy":
        _dist_desc = (
            "Distance uses OSRM road-network distances for both the walk-threshold test "
            "and the transit-distance proxy; pedestrian routes are not separately modeled."
        )
        _dist_label, _dist_status = "OSRM road network", "Routed (road proxy)"
    else:
        _dist_desc = "Distance is estimated as straight-line distance x 1.28."
        _dist_label, _dist_status = "Straight-line x 1.28", "Approximate"

    st.markdown(
        "Gaussian two-step floating catchment area (2SFCA), 30 min catchment. "
        "Travel time = walk if under the threshold, otherwise access walk + wait + "
        "estimated transit ride. " + _dist_desc
    )
    st.markdown("### Data status")
    def src(name, n, label):
        data_dir = Path(__file__).parent / "data"
        if name == "schools" and not (data_dir / "schools.csv").exists() and (data_dir / "schools_2gis.csv").exists():
            return [label, f"data/schools_2gis.csv → normalized, {n} rows", "Loaded; verify attributes"]
        return [label, f"data/{name}.csv, {n} rows", "Loaded"] if (data_dir / f"{name}.csv").exists() \
            else [label, f"Seed sample, {n} rows", "Unverified"]
    st.dataframe(pd.DataFrame([
        src("districts", len(districts), "Areas"),
        src("schools", len(schools_all), "Schools (inventory)"),
        ["General schools in model", f"{len(schools)} rows", f"{_special_removed} special-purpose excluded" if _special_removed else "All included"],
        src("amenities", len(amenities), "Amenities"),
        ["Children", "Population x child share", "Estimated"],
        ["Travel distance", _dist_label, _dist_status]],
        columns=["Dataset", "Source", "Status"]), hide_index=True, width="stretch")
    st.markdown("### Export")
    c1, c2 = st.columns(2)
    c1.download_button("Areas CSV", times.to_csv(index=False).encode("utf-8-sig"),
                       "areas.csv", "text/csv")
    c2.download_button("Scenarios CSV", sc.to_csv(index=False).encode("utf-8-sig"),
                       "scenarios.csv", "text/csv")
