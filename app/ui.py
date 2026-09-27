"""
Streamlit Web Dashboard for Airbnb Price Prediction.
"""
import io
import os
import requests
import pandas as pd
import numpy as np
import streamlit as st

# Configure page
st.set_page_config(
    page_title="Airbnb Price Predictor AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_DEFAULT_URL = os.getenv("API_URL", "http://localhost:8000")

# Custom CSS for modern visual styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF385C 0%, #E00B41 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6c757d;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-box {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    .price-value {
        font-size: 2.4rem;
        font-weight: 800;
        color: #FF385C;
    }
    .price-sub {
        font-size: 0.9rem;
        color: #6c757d;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar settings
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/6/69/Airbnb_Logo_B%C3%A9lo.svg", width=140)
    st.markdown("### ⚙️ Service Settings")
    api_url = st.text_input("FastAPI Endpoint URL", value=API_DEFAULT_URL)

    st.markdown("---")
    st.markdown("### 📡 API Connection Status")

    api_connected = False
    try:
        resp = requests.get(f"{api_url}/health", timeout=2)
        if resp.status_code == 200 and resp.json().get("model_loaded"):
            st.success("🟢 API Connected & Model Ready")
            api_connected = True
        else:
            st.warning("🟡 API Online (Model warming up)")
    except Exception:
        st.error("🔴 API Offline (Check localhost:8000)")

    st.markdown("---")
    st.info("💡 **Tip**: Choose from quick preset templates below or input custom property parameters.")


# Main App Layout
st.markdown('<div class="main-header">Airbnb AI Price Prediction Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Production-ready real estate valuation and pricing optimization service.</div>', unsafe_allow_html=True)

tabs = st.tabs(["🏡 Single Property Valuation", "📊 Batch Estimator (CSV)", "📈 Model Performance & Metrics"])

BOROUGH_COORDS = {
    "Manhattan": (40.7831, -73.9712),
    "Brooklyn": (40.6782, -73.9442),
    "Queens": (40.7282, -73.7949),
    "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
}

# --- TAB 1: Single Property Estimation ---
with tabs[0]:
    col_presets, col_blank = st.columns([3, 1])
    with col_presets:
        preset = st.selectbox(
            "Quick Load Preset Template:",
            ["Custom Listing", "Manhattan Luxury Suite (Entire Apt)", "Brooklyn Cozy Studio (Entire Apt)", "Queens Budget Room (Private Room)"]
        )

    # Preset values
    if preset == "Manhattan Luxury Suite (Entire Apt)":
        p_ng, p_rt, p_acc, p_bed, p_bath, p_min, p_rev, p_rpm, p_host, p_avail = (
            "Manhattan", "Entire home/apt", 4, 2, 2.0, 3, 65, 3.2, 3, 280
        )
    elif preset == "Brooklyn Cozy Studio (Entire Apt)":
        p_ng, p_rt, p_acc, p_bed, p_bath, p_min, p_rev, p_rpm, p_host, p_avail = (
            "Brooklyn", "Entire home/apt", 2, 1, 1.0, 2, 30, 2.1, 1, 190
        )
    elif preset == "Queens Budget Room (Private Room)":
        p_ng, p_rt, p_acc, p_bed, p_bath, p_min, p_rev, p_rpm, p_host, p_avail = (
            "Queens", "Private room", 1, 1, 1.0, 1, 12, 0.8, 1, 100
        )
    else:
        p_ng, p_rt, p_acc, p_bed, p_bath, p_min, p_rev, p_rpm, p_host, p_avail = (
            "Manhattan", "Entire home/apt", 2, 1, 1.0, 2, 15, 1.2, 1, 180
        )

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📍 Location Details")
        ng_options = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
        selected_ng = st.selectbox("Borough / Area", ng_options, index=ng_options.index(p_ng))
        default_lat, default_lon = BOROUGH_COORDS[selected_ng]
        lat = st.number_input("Latitude", value=float(default_lat), format="%.5f")
        lon = st.number_input("Longitude", value=float(default_lon), format="%.5f")

    with col2:
        st.markdown("#### 🛏️ Space & Layout")
        rt_options = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]
        selected_rt = st.selectbox("Room Type", rt_options, index=rt_options.index(p_rt))
        accommodates = st.slider("Guest Capacity (Accommodates)", min_value=1, max_value=16, value=int(p_acc))
        bedrooms = st.slider("Bedrooms", min_value=1, max_value=10, value=int(p_bed))
        bathrooms = st.slider("Bathrooms", min_value=0.5, max_value=8.0, value=float(p_bath), step=0.5)

    with col3:
        st.markdown("#### 📜 Booking & Popularity")
        min_nights = st.number_input("Minimum Nights", min_value=1, max_value=365, value=int(p_min))
        availability_365 = st.slider("Yearly Availability (Days)", min_value=0, max_value=365, value=int(p_avail))
        num_reviews = st.number_input("Total Lifetime Reviews", min_value=0, max_value=2000, value=int(p_rev))
        reviews_pm = st.number_input("Reviews per Month", min_value=0.0, max_value=50.0, value=float(p_rpm), step=0.1)
        host_listings = st.number_input("Host Total Listings", min_value=1, max_value=200, value=int(p_host))

    # Map preview
    with st.expander("🗺️ Preview Property Coordinates Map", expanded=False):
        map_df = pd.DataFrame({"lat": [lat], "lon": [lon]})
        st.map(map_df, zoom=12)

    st.markdown("---")

    if st.button("🔮 Calculate Optimal Nightly Price", type="primary", use_container_width=True):
        payload = {
            "neighbourhood_group": selected_ng,
            "room_type": selected_rt,
            "latitude": lat,
            "longitude": lon,
            "accommodates": accommodates,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "minimum_nights": min_nights,
            "number_of_reviews": num_reviews,
            "reviews_per_month": reviews_pm,
            "calculated_host_listings_count": host_listings,
            "availability_365": availability_365,
        }

        try:
            with st.spinner("Executing ML inference pipeline..."):
                resp = requests.post(f"{api_url}/predict", json=payload, timeout=5)

            if resp.status_code == 200:
                result = resp.json()
                price = result["predicted_price"]
                low = result["price_range_low"]
                high = result["price_range_high"]

                st.markdown("### 🏷️ Valuation Output")
                res_col1, res_col2, res_col3 = st.columns(3)

                with res_col1:
                    st.markdown(f"""
                    <div class="metric-box">
                        <div class="price-sub">RECOMMENDED PRICE</div>
                        <div class="price-value">${price:.2f}</div>
                        <div class="price-sub">USD per night</div>
                    </div>
                    """, unsafe_allow_html=True)

                with res_col2:
                    st.markdown(f"""
                    <div class="metric-box">
                        <div class="price-sub">ESTIMATED RANGE (90% CI)</div>
                        <div style="font-size: 1.8rem; font-weight: 700; color: #2b2d42; margin-top: 0.4rem;">
                            ${low:.2f} - ${high:.2f}
                        </div>
                        <div class="price-sub">Target sweet spot for max occupancy</div>
                    </div>
                    """, unsafe_allow_html=True)

                with res_col3:
                    monthly_rev = price * 30 * (availability_365 / 365.0) * 0.72
                    st.markdown(f"""
                    <div class="metric-box">
                        <div class="price-sub">EST. MONTHLY EARNINGS</div>
                        <div style="font-size: 1.8rem; font-weight: 700; color: #2a9d8f; margin-top: 0.4rem;">
                            ${monthly_rev:,.2f}
                        </div>
                        <div class="price-sub">At 72% average occupancy</div>
                    </div>
                    """, unsafe_allow_html=True)

            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")

        except Exception as e:
            st.error(f"Failed to connect to inference endpoint at {api_url}: {e}")


# --- TAB 2: Batch CSV Estimator ---
with tabs[1]:
    st.markdown("### 📂 Upload Batch Listings (CSV)")
    st.write("Upload a CSV file containing multiple listings to get instant batch predictions.")

    sample_csv_data = """neighbourhood_group,room_type,latitude,longitude,accommodates,bedrooms,bathrooms,minimum_nights,number_of_reviews,reviews_per_month,calculated_host_listings_count,availability_365
Manhattan,Entire home/apt,40.7831,-73.9712,4,2,2.0,3,45,2.5,2,220
Brooklyn,Private room,40.6782,-73.9442,2,1,1.0,2,15,1.2,1,150
Queens,Entire home/apt,40.7282,-73.7949,3,1,1.0,1,8,0.7,1,300
Bronx,Private room,40.8448,-73.8648,1,1,1.0,1,4,0.3,1,90
"""
    st.download_button(
        "📥 Download Sample CSV Template",
        data=sample_csv_data,
        file_name="airbnb_batch_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.write(f"**Loaded {len(df_upload)} listings:**")
            st.dataframe(df_upload.head(), use_container_width=True)

            if st.button("🚀 Run Batch Prediction", type="primary"):
                records = df_upload.to_dict(orient="records")
                with st.spinner("Processing batch predictions..."):
                    resp = requests.post(f"{api_url}/predict/batch", json={"listings": records}, timeout=30)

                if resp.status_code == 200:
                    batch_res = resp.json()
                    preds = [item["predicted_price"] for item in batch_res["predictions"]]
                    df_upload["predicted_price"] = preds
                    df_upload["price_range_low"] = [item["price_range_low"] for item in batch_res["predictions"]]
                    df_upload["price_range_high"] = [item["price_range_high"] for item in batch_res["predictions"]]

                    st.success(f"Successfully processed {len(preds)} listings! Mean Price: ${batch_res['mean_predicted_price']:.2f}")

                    # Summary cards
                    b_col1, b_col2, b_col3 = st.columns(3)
                    b_col1.metric("Total Listings", len(preds))
                    b_col2.metric("Mean Price", f"${batch_res['mean_predicted_price']:.2f}")
                    b_col3.metric("Max Price", f"${max(preds):.2f}")

                    st.dataframe(df_upload, use_container_width=True)

                    # Export button
                    csv_buffer = io.StringIO()
                    df_upload.to_csv(csv_buffer, index=False)
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=csv_buffer.getvalue(),
                        file_name="airbnb_predictions_output.csv",
                        mime="text/csv",
                    )
                else:
                    st.error(f"Batch prediction error: {resp.text}")

        except Exception as err:
            st.error(f"Error parsing or processing CSV: {err}")


# --- TAB 3: Model Information & Health ---
with tabs[2]:
    st.markdown("### 📊 Active Model Inspection")
    try:
        resp = requests.get(f"{api_url}/model/info", timeout=3)
        if resp.status_code == 200:
            m_info = resp.json()
            st.json(m_info)
        else:
            st.warning(f"Could not retrieve model info: {resp.text}")
    except Exception as e:
        st.info("Start the FastAPI server (`python -m uvicorn api.main:app --reload`) to inspect live model telemetry.")
