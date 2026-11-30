"""
Streamlit dashboard for the Airbnb nightly-price estimator (a client of the FastAPI service).

Run with:  streamlit run ui.py
Theme tokens live in .streamlit/config.toml; everything else is in the CSS block below.
"""
import io
import json
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Airbnb price estimator",
    page_icon=":material/real_estate_agent:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API_DEFAULT_URL = os.getenv("API_URL", "http://localhost:8000")

# Areas offered in the form. The trained model may cover other cities; extend this dict
# (name -> (lat, lon)) so the form matches the markets the model was trained on.
AREAS = {
    "Manhattan": (40.7831, -73.9712),
    "Brooklyn": (40.6782, -73.9442),
    "Queens": (40.7282, -73.7949),
    "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
}
ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]

# Form label -> the amenity string Airbnb uses (what the model's amenity flags are matched on)
AMENITIES = {
    "Pool": "Pool",
    "Hot tub": "Hot tub",
    "Air conditioning": "Air conditioning",
    "Free parking": "Free parking on premises",
    "Dedicated workspace": "Dedicated workspace",
}

DEFAULTS = {
    "area": "Manhattan", "room": "Entire home/apt",
    "lat": AREAS["Manhattan"][0], "lon": AREAS["Manhattan"][1],
    "accommodates": 2, "bedrooms": 1, "bathrooms": 1.0,
    "min_nights": 2, "availability": 180,
    "reviews": 15, "reviews_pm": 1.2, "host_listings": 1,
    "amenities": [],
}


def _preset(area, room, acc, bed, bath, min_n, avail, reviews, rpm, host, amenities):
    lat, lon = AREAS[area]
    return {
        "area": area, "room": room, "lat": lat, "lon": lon,
        "accommodates": acc, "bedrooms": bed, "bathrooms": bath,
        "min_nights": min_n, "availability": avail,
        "reviews": reviews, "reviews_pm": rpm, "host_listings": host,
        "amenities": amenities,
    }


PRESETS = {
    "Custom listing": None,
    "Manhattan, entire apartment": _preset("Manhattan", "Entire home/apt", 4, 2, 2.0, 3, 280, 65, 3.2, 3,
                                           ["Air conditioning", "Dedicated workspace"]),
    "Brooklyn, studio": _preset("Brooklyn", "Entire home/apt", 2, 1, 1.0, 2, 190, 30, 2.1, 1,
                                ["Air conditioning"]),
    "Queens, private room": _preset("Queens", "Private room", 1, 1, 1.0, 1, 100, 12, 0.8, 1, []),
}

REQUIRED_COLUMNS = [
    "neighbourhood_group", "room_type", "latitude", "longitude", "accommodates", "bedrooms",
    "bathrooms", "minimum_nights", "number_of_reviews", "reviews_per_month",
    "calculated_host_listings_count", "availability_365",
]

SAMPLE_CSV = """neighbourhood_group,room_type,latitude,longitude,accommodates,bedrooms,bathrooms,minimum_nights,number_of_reviews,reviews_per_month,calculated_host_listings_count,availability_365
Manhattan,Entire home/apt,40.7831,-73.9712,4,2,2.0,3,45,2.5,2,220
Brooklyn,Private room,40.6782,-73.9442,2,1,1.0,2,15,1.2,1,150
Queens,Entire home/apt,40.7282,-73.7949,3,1,1.0,1,8,0.7,1,300
Bronx,Private room,40.8448,-73.8648,1,1,1.0,1,4,0.3,1,90
"""

# ----------------------------------------------------------------------------------------
# Styling: one ground, one accent (no violet), one radius pair, IBM Plex for text and numbers
# ----------------------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root {
  --ground: #F6F5F2; --surface: #FFFFFF; --ink: #15181E; --muted: #5B6270; --line: #E3E0DA;
  --accent: #0B6E63; --accent-hover: #09594F; --accent-wash: #DCEBE8;
  --ok: #1A7F5A; --warn: #A15C07; --bad: #B42318;
  --r-sm: 6px; --r: 10px;
  --font: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'IBM Plex Mono', ui-monospace, 'SF Mono', Menlo, Consolas, monospace;
}
html, body, .stApp, [data-testid="stAppViewContainer"], p, label, button, input, textarea, select,
h1, h2, h3, [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { font-family: var(--font); }
.stApp { background: var(--ground); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 1160px; margin-left: auto; margin-right: auto; padding: 2.5rem 1.5rem 5rem; }

/* header */
.app-head { animation: enter .5s ease both; }
.kicker { font-size: 13px; font-weight: 500; color: var(--accent); letter-spacing: .02em; margin-bottom: 6px; }
.app-title { font-size: 34px; line-height: 1.15; font-weight: 600; letter-spacing: -0.015em; margin: 0; color: var(--ink); }
.app-sub { color: var(--muted); font-size: 16px; line-height: 1.5; margin: 8px 0 0; max-width: 56ch; }
.pill { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 500;
  padding: 6px 12px; border: 1px solid var(--line); border-radius: 999px; background: var(--surface); color: var(--ink); }
.pill .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
.pill.ready .dot { background: var(--ok); } .pill.warming .dot { background: var(--warn); } .pill.offline .dot { background: var(--bad); }

/* tabs */
[data-baseweb="tab-list"] { gap: 28px; border-bottom: 1px solid var(--line); }
button[data-baseweb="tab"] { padding: 12px 0; background: transparent; color: var(--muted); font-weight: 500; font-size: 15px; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--ink); }
button[data-baseweb="tab"]:hover { color: var(--ink); }
[data-baseweb="tab-highlight"] { background: var(--accent); height: 2px; }
[data-baseweb="tab-border"] { display: none; }

/* cards */
[class*="st-key-card-"] { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r); padding: 22px 24px; }
.group-title { font-size: 15px; font-weight: 600; color: var(--ink); margin: 0 0 4px; }
.group-note { font-size: 13px; color: var(--muted); margin: 0; }

/* result panel */
.result { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r); padding: 28px; }
.result .label { font-size: 13px; font-weight: 500; color: var(--muted); }
.result .price { font-family: var(--mono); font-size: 56px; line-height: 1.05; font-weight: 600;
  letter-spacing: -0.02em; margin-top: 10px; font-variant-numeric: tabular-nums; color: var(--ink); }
.result .price .cur, .result .price .dec { font-size: 28px; color: var(--muted); }
.result .price .cur { margin-right: 3px; vertical-align: top; position: relative; top: 6px; }
.result .unit { font-size: 14px; color: var(--muted); margin-top: 6px; }
.result .range { margin-top: 26px; }
.result .track { position: relative; height: 6px; border-radius: 3px; background: var(--accent-wash); }
.result .mark { position: absolute; top: -5px; width: 3px; height: 16px; border-radius: 2px; background: var(--accent); }
.result .bounds { display: flex; justify-content: space-between; margin-top: 12px; font-family: var(--mono);
  font-size: 14px; font-variant-numeric: tabular-nums; color: var(--ink); }
.result .bounds span small { display: block; font-family: var(--font); font-size: 12px; color: var(--muted); margin-bottom: 2px; }
.result .bounds span:last-child { text-align: right; }
.result.empty .price { color: #B9B5AD; }
.result .hint { margin-top: 18px; font-size: 14px; color: var(--muted); line-height: 1.5; }
.stale { font-size: 13px; color: var(--warn); margin: 10px 2px 0; }
.revenue-figure { font-family: var(--mono); font-size: 30px; font-weight: 600; margin-top: 10px; font-variant-numeric: tabular-nums; }

/* native widgets */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r); padding: 16px 18px; }
[data-testid="stMetricLabel"] { color: var(--muted); font-size: 13px; }
[data-testid="stMetricValue"] { font-family: var(--mono); font-weight: 600; font-size: 26px; font-variant-numeric: tabular-nums; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: var(--r); overflow: hidden; }
[data-testid="stFileUploaderDropzone"] { background: var(--surface); border: 1px dashed #C9C5BC; border-radius: var(--r); }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: var(--r); background: var(--surface); }

/* buttons: step on hover, press on click */
button[kind="primary"], button[kind="secondary"], [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
  border-radius: var(--r-sm); font-weight: 500; min-height: 44px; transition: transform .15s ease, background-color .15s ease, border-color .15s ease;
}
button[kind="primary"], [data-testid="stBaseButton-primary"] { background: var(--accent); border: 1px solid var(--accent); color: #fff; }
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { background: var(--accent-hover); border-color: var(--accent-hover); color: #fff; transform: translateY(-1px); }
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }
button:active { transform: translateY(0) scale(.99) !important; }
button:focus-visible, input:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

@keyframes enter { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
@media (max-width: 640px) { .app-title { font-size: 28px; } .result .price { font-size: 44px; } }
</style>
"""


def html(markup: str) -> None:
    """Render raw HTML/CSS. Blank lines are removed because markdown ends an HTML block at one."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


html(CSS)

for _key, _val in DEFAULTS.items():
    st.session_state.setdefault(_key, _val)
st.session_state.setdefault("preset", "Custom listing")
st.session_state.setdefault("occupancy", 60)
st.session_state.setdefault("api_url", API_DEFAULT_URL)


# ----------------------------------------------------------------------------------------
# API access (health and model info are cached so widget changes don't hammer the service)
# ----------------------------------------------------------------------------------------
@st.cache_data(ttl=10, show_spinner=False)
def check_health(url: str) -> str:
    try:
        resp = requests.get(f"{url}/health", timeout=2)
        if resp.status_code == 200 and resp.json().get("model_loaded"):
            return "ready"
        return "warming"
    except Exception:
        return "offline"


@st.cache_data(ttl=30, show_spinner=False)
def fetch_model_info(url: str):
    try:
        resp = requests.get(f"{url}/model/info", timeout=3)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"The API answered {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        return None, str(exc)


def apply_preset() -> None:
    values = PRESETS[st.session_state["preset"]]
    if values:
        st.session_state.update(values)


def sync_coordinates() -> None:
    lat, lon = AREAS[st.session_state["area"]]
    st.session_state["lat"], st.session_state["lon"] = lat, lon


def build_payload() -> dict:
    s = st.session_state
    payload = {
        "neighbourhood_group": s["area"],
        "room_type": s["room"],
        "latitude": float(s["lat"]),
        "longitude": float(s["lon"]),
        "accommodates": int(s["accommodates"]),
        "bedrooms": int(s["bedrooms"]),
        "bathrooms": float(s["bathrooms"]),
        "minimum_nights": int(s["min_nights"]),
        "number_of_reviews": int(s["reviews"]),
        "reviews_per_month": float(s["reviews_pm"]),
        "calculated_host_listings_count": int(s["host_listings"]),
        "availability_365": int(s["availability"]),
    }
    if s["amenities"]:  # sent only when chosen, so the request is unchanged for a bare listing
        payload["amenities"] = json.dumps([AMENITIES[a] for a in s["amenities"]])
    return payload


def money(value: float) -> str:
    return f"${value:,.2f}"


# ----------------------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------------------
head_text, head_status, head_conn = st.columns([6, 2, 1.4], vertical_alignment="center")
with head_conn:
    with st.popover("Connection", icon=":material/settings:", width="stretch"):
        st.text_input("API address", key="api_url", help="Base URL of the FastAPI service.")
api_url = st.session_state["api_url"].rstrip("/")
status = check_health(api_url)
status_text = {"ready": "API connected", "warming": "API starting up", "offline": "API offline"}[status]

with head_text:
    html("""
    <div class="app-head">
      <div class="kicker">Airbnb listings</div>
      <h1 class="app-title">Nightly price estimator</h1>
      <p class="app-sub">Estimate what a listing should charge per night. Trained on public Inside Airbnb data.</p>
    </div>
    """)
with head_status:
    html(f'<div style="text-align:right"><span class="pill {status}"><span class="dot"></span>{status_text}</span></div>')

st.write("")
tab_single, tab_batch, tab_model = st.tabs(["Single listing", "Batch (CSV)", "Model"])


# ----------------------------------------------------------------------------------------
# Single listing
# ----------------------------------------------------------------------------------------
with tab_single:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.selectbox("Start from", list(PRESETS), key="preset", on_change=apply_preset)

        with st.container(key="card-location"):
            html('<p class="group-title">Location</p>')
            st.selectbox("Area", list(AREAS), key="area", on_change=sync_coordinates)
            c1, c2 = st.columns(2)
            c1.number_input("Latitude", key="lat", min_value=-90.0, max_value=90.0, step=0.001, format="%.5f")
            c2.number_input("Longitude", key="lon", min_value=-180.0, max_value=180.0, step=0.001, format="%.5f")

        with st.container(key="card-space"):
            html('<p class="group-title">Space</p>')
            st.selectbox("Room type", ROOM_TYPES, key="room")
            st.slider("Guests it sleeps", 1, 16, key="accommodates")
            s1, s2 = st.columns(2)
            s1.slider("Bedrooms", 1, 10, key="bedrooms")
            s2.slider("Bathrooms", 0.5, 8.0, step=0.5, key="bathrooms")
            st.pills("Amenities", list(AMENITIES), selection_mode="multi", key="amenities")

        with st.container(key="card-booking"):
            html('<p class="group-title">Booking and reviews</p>')
            b1, b2 = st.columns(2)
            b1.number_input("Minimum nights", 1, 365, key="min_nights")
            b2.number_input("Host's total listings", 1, 200, key="host_listings")
            st.slider("Days available per year", 0, 365, key="availability")
            r1, r2 = st.columns(2)
            r1.number_input("Lifetime reviews", 0, 2000, key="reviews")
            r2.number_input("Reviews per month", 0.0, 50.0, step=0.1, key="reviews_pm")

    with right:
        estimate = st.button("Estimate price", type="primary", width="stretch", icon=":material/calculate:")
        if estimate:
            payload = build_payload()
            try:
                with st.spinner("Estimating..."):
                    resp = requests.post(f"{api_url}/predict", json=payload, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state["single_result"] = {
                        "price": data["predicted_price"],
                        "low": data["price_range_low"],
                        "high": data["price_range_high"],
                        "payload": payload,
                    }
                    st.session_state.pop("single_error", None)
                else:
                    st.session_state["single_error"] = f"The API returned {resp.status_code}: {resp.text[:300]}"
            except requests.RequestException as exc:
                st.session_state["single_error"] = f"Could not reach the API at {api_url}. {exc}"

        if st.session_state.get("single_error"):
            st.error(st.session_state["single_error"])

        result = st.session_state.get("single_result")
        if result:
            whole, dec = f"{result['price']:,.2f}".split(".")
            span = result["high"] - result["low"]
            pos = 50.0 if span <= 0 else min(100.0, max(0.0, (result["price"] - result["low"]) / span * 100))
            html(f"""
            <div class="result">
              <div class="label">Estimated nightly price</div>
              <div class="price"><span class="cur">$</span>{whole}<span class="dec">.{dec}</span></div>
              <div class="unit">USD per night</div>
              <div class="range">
                <div class="track"><div class="mark" style="left:calc({pos:.1f}% - 1px)"></div></div>
                <div class="bounds"><span><small>Low</small>{money(result['low'])}</span><span><small>High</small>{money(result['high'])}</span></div>
              </div>
            </div>
            """)
            if result["payload"] != build_payload():
                html('<p class="stale">The inputs changed since this estimate. Select Estimate price to update it.</p>')

            with st.container(key="card-revenue"):
                html('<p class="group-title">Monthly revenue</p>')
                st.slider("Share of nights booked", 10, 100, step=5, format="%d%%", key="occupancy")
                avail_share = result["payload"]["availability_365"] / 365.0
                booked = min(st.session_state["occupancy"] / 100.0, avail_share)
                html(f'<div class="revenue-figure">{money(result["price"] * 30 * booked)}</div>')
                if booked < st.session_state["occupancy"] / 100.0:
                    html(f'<p class="group-note">Capped at the {result["payload"]["availability_365"]} days a year this listing is open.</p>')
        else:
            html("""
            <div class="result empty">
              <div class="label">Estimated nightly price</div>
              <div class="price"><span class="cur">$</span>&mdash;</div>
              <div class="hint">Enter the listing details, then select Estimate price.</div>
            </div>
            """)

        with st.expander("Show location on map"):
            st.map(pd.DataFrame({"lat": [st.session_state["lat"]], "lon": [st.session_state["lon"]]}), zoom=11)


# ----------------------------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------------------------
with tab_batch:
    st.write("")
    top_l, top_r = st.columns([4, 1.4], vertical_alignment="center")
    with top_l:
        html("""
        <p class="group-title">Estimate many listings at once</p>
        <p class="group-note">Upload a CSV with one listing per row. Extra columns are kept in the output.</p>
        """)
    with top_r:
        st.download_button("Download template", SAMPLE_CSV, file_name="airbnb_batch_template.csv",
                           mime="text/csv", icon=":material/download:", width="stretch")

    uploaded = st.file_uploader("Listings CSV", type=["csv"], label_visibility="collapsed")

    if uploaded is not None:
        source_id = (uploaded.name, uploaded.size)
        try:
            df_upload = pd.read_csv(uploaded)
        except Exception as err:
            st.error(f"Could not read that file as CSV: {err}")
            df_upload = None

        if df_upload is not None:
            missing = [c for c in REQUIRED_COLUMNS if c not in df_upload.columns]
            st.markdown(f"**{len(df_upload):,} listings loaded**")
            st.dataframe(df_upload.head(8), width="stretch", hide_index=True)

            if missing:
                st.error("Missing columns: " + ", ".join(missing) + ". Download the template to see the expected layout.")
            elif st.button("Run batch estimate", type="primary", icon=":material/play_arrow:"):
                records = json.loads(df_upload.to_json(orient="records"))  # NaN -> null, plain Python types
                try:
                    with st.spinner(f"Estimating {len(records):,} listings..."):
                        resp = requests.post(f"{api_url}/predict/batch", json={"listings": records}, timeout=60)
                    if resp.status_code == 200:
                        items = resp.json()["predictions"]
                        out = df_upload.copy()
                        out["predicted_price"] = [i["predicted_price"] for i in items]
                        out["price_range_low"] = [i["price_range_low"] for i in items]
                        out["price_range_high"] = [i["price_range_high"] for i in items]
                        st.session_state["batch_result"] = (source_id, out)
                    else:
                        st.error(f"The API returned {resp.status_code}: {resp.text[:300]}")
                except requests.RequestException as exc:
                    st.error(f"Could not reach the API at {api_url}. {exc}")

            stored = st.session_state.get("batch_result")
            if stored and stored[0] == source_id:  # kept in session state so the download click doesn't wipe it
                out = stored[1]
                prices = out["predicted_price"]
                st.write("")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Listings", f"{len(out):,}")
                m2.metric("Mean price", money(prices.mean()))
                m3.metric("Median price", money(prices.median()))
                m4.metric("Range", f"{money(prices.min())} to {money(prices.max())}")
                st.write("")
                st.dataframe(
                    out, width="stretch", hide_index=True,
                    column_config={
                        "predicted_price": st.column_config.NumberColumn("Predicted price", format="$%.2f"),
                        "price_range_low": st.column_config.NumberColumn("Low", format="$%.2f"),
                        "price_range_high": st.column_config.NumberColumn("High", format="$%.2f"),
                    },
                )
                buffer = io.StringIO()
                out.to_csv(buffer, index=False)
                st.download_button("Download predictions (CSV)", buffer.getvalue(),
                                   file_name="airbnb_predictions.csv", mime="text/csv",
                                   icon=":material/download:")


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------
with tab_model:
    st.write("")
    info, error = fetch_model_info(api_url)
    if error or not isinstance(info, dict):
        st.warning(f"Model details are unavailable. {error or ''}".strip())
        st.caption("Start the API with `python -m uvicorn api.main:app --reload` and reopen this tab.")
    else:
        currency = info.get("currency", "USD")
        trained = str(info.get("training_date", ""))[:10]
        facts = [info.get("model_type"), f"trained {trained}" if trained else None,
                 f"{info['n_train_samples']:,} training rows" if info.get("n_train_samples") else None,
                 f"{info['n_test_samples']:,} test rows" if info.get("n_test_samples") else None]
        html(f'<p class="group-title">Active model</p><p class="group-note">{" · ".join(f for f in facts if f)}</p>')
        st.write("")

        scores, base = info.get("metrics"), info.get("baseline_city_median") or {}
        if isinstance(scores, dict):
            spec = [("MAE", "MAE", "$"), ("RMSE", "RMSE", "$"), ("MedAPE_pct", "Median error", "%"), ("R2_Score", "R²", "")]
            cols = st.columns(len(spec))
            for col, (key, label, unit) in zip(cols, spec):
                if key not in scores:
                    continue
                value = scores[key]
                text = f"${value:,.2f}" if unit == "$" else f"{value:.1f}%" if unit == "%" else f"{value:.3f}"
                delta = None
                if key in base:
                    diff = value - base[key]
                    sign = "+" if diff >= 0 else "-"
                    if unit == "$":
                        delta = f"{sign}${abs(diff):,.2f} vs city median"
                    elif unit == "%":
                        delta = f"{sign}{abs(diff):.1f} pts vs city median"
                    else:
                        delta = f"{sign}{abs(diff):.3f} vs city median"
                col.metric(label, text, delta=delta, delta_color="normal" if key == "R2_Score" else "inverse")
            st.caption(f"Scored on a held-out test set, in {currency}. The comparison is against predicting each city's median price.")

        per_city = info.get("per_city")
        if isinstance(per_city, dict) and per_city:
            st.write("")
            html('<p class="group-title">By city</p>')
            table = pd.DataFrame(per_city).T.reset_index().rename(columns={
                "index": "City", "n_test": "Test rows", "MedAPE_pct": "Median error (%)", "R2_Score": "R²"})
            st.dataframe(table, width="stretch", hide_index=True)

        with st.expander("Raw response"):
            st.json(info)