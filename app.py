from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="India PM2.5 Prediction Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
        height: 100%;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #cbd5e1;
        margin-top: 0.25rem;
    }
    .disclaimer-box {
        background-color: rgba(180, 83, 9, 0.16);
        border-left: 4px solid #f59e0b;
        border-radius: 6px;
        padding: 0.9rem 1.15rem;
        color: #fde68a;
        font-size: 0.88rem;
        margin-top: 1.25rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants & Reference Tables
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "india_pm25_model.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.pkl"
CITY_INFO_PATH = BASE_DIR / "city_info.pkl"

WMO_WEATHER_CODES: Dict[int, str] = {
    0: "0 - Clear sky",
    1: "1 - Mainly clear",
    2: "2 - Partly cloudy",
    3: "3 - Overcast",
    45: "45 - Fog",
    48: "48 - Depositing rime fog",
    51: "51 - Light drizzle",
    53: "53 - Moderate drizzle",
    55: "55 - Dense drizzle",
    61: "61 - Slight rain",
    63: "63 - Moderate rain",
    65: "65 - Heavy rain",
    71: "71 - Slight snow fall",
    73: "73 - Moderate snow fall",
    75: "75 - Heavy snow fall",
    80: "80 - Slight rain showers",
    81: "81 - Moderate rain showers",
    82: "82 - Violent rain showers",
    95: "95 - Thunderstorm",
    96: "96 - Thunderstorm with slight hail",
    99: "99 - Thunderstorm with heavy hail",
}

MONTH_NAMES: Dict[int, str] = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}

MID_MONTH_DAYOFYEAR: Dict[int, int] = {
    1: 15,
    2: 46,
    3: 74,
    4: 105,
    5: 135,
    6: 166,
    7: 196,
    8: 227,
    9: 258,
    10: 288,
    11: 319,
    12: 349,
}


# ---------------------------------------------------------------------------
# Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Random Forest model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner="Loading feature schema and city metadata...")
def load_metadata() -> Tuple[List[str], pd.DataFrame]:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Feature columns file not found: {FEATURES_PATH}")
    if not CITY_INFO_PATH.exists():
        raise FileNotFoundError(f"City info file not found: {CITY_INFO_PATH}")

    feature_columns = list(joblib.load(FEATURES_PATH))
    city_info = joblib.load(CITY_INFO_PATH)
    if not isinstance(city_info, pd.DataFrame):
        city_info = pd.DataFrame(city_info)
    return feature_columns, city_info


# ---------------------------------------------------------------------------
# Domain Helpers
# ---------------------------------------------------------------------------
def classify_pm25(pm25: float) -> Tuple[str, str, str]:
    """Return (category, hex_color, health_note) using India NAQI PM2.5 bands."""
    if pm25 <= 30:
        return "Good", "#16a34a", "Minimal impact"
    if pm25 <= 60:
        return "Satisfactory", "#65a30d", "Minor breathing discomfort to sensitive people"
    if pm25 <= 90:
        return "Moderate", "#ca8a04", "Breathing discomfort to people with lung/heart disease"
    if pm25 <= 120:
        return "Poor", "#ea580c", "Breathing discomfort on prolonged exposure"
    if pm25 <= 250:
        return "Very Poor", "#dc2626", "Respiratory illness on prolonged exposure"
    return "Severe", "#7f1d1d", "Affects healthy people and seriously impacts existing conditions"


def validate_inputs(params: Dict[str, float]) -> List[str]:
    """Validate user inputs and return a list of human-readable error strings."""
    errors: List[str] = []
    for name, val in params.items():
        if val is None or not np.isfinite(val):
            errors.append(f"'{name}' must be a valid finite number.")

    if errors:
        return errors

    checks = [
        ("temperature_2m_mean", -30.0, 55.0, "Temperature must be between -30°C and 55°C."),
        ("precipitation_sum", 0.0, 1000.0, "Precipitation must be >= 0 mm."),
        ("relative_humidity_2m_mean", 0.0, 100.0, "Relative humidity must be between 0% and 100%."),
        ("wind_speed_10m_max", 0.0, 250.0, "Wind speed must be >= 0 km/h."),
        ("wind_direction_10m_dominant", 0.0, 360.0, "Wind direction must be between 0° and 360°."),
        ("shortwave_radiation_sum", 0.0, 45.0, "Shortwave radiation must be >= 0 MJ/m²."),
        ("et0_fao_evapotranspiration", 0.0, 25.0, "Evapotranspiration must be >= 0 mm."),
        ("weather_code", 0, 99, "Weather code must be an integer between 0 and 99."),
        ("month", 1, 12, "Month must be between 1 and 12."),
        ("dayofyear", 1, 366, "Day of year must be between 1 and 366."),
    ]
    for key, low, high, msg in checks:
        if not (low <= params[key] <= high):
            errors.append(msg)
    return errors


def build_feature_row(
    feature_columns: List[str],
    city_name: str,
    latitude: float,
    longitude: float,
    elevation_m: float,
    weather_params: Dict[str, float],
) -> pd.DataFrame:
    """Construct a single-row DataFrame matching the exact 63 training features and order."""
    row: Dict[str, float] = {col: 0.0 for col in feature_columns}
    row["latitude"] = float(latitude)
    row["longitude"] = float(longitude)
    row["elevation_m"] = float(elevation_m)

    for key, val in weather_params.items():
        if key in row:
            row[key] = float(val)

    city_col = f"city_{city_name}"
    if city_col not in row:
        raise ValueError(f"City column '{city_col}' not found in training feature schema.")
    row[city_col] = 1.0

    df = pd.DataFrame([row], columns=feature_columns)
    return df


def build_seasonal_profile(
    model,
    feature_columns: List[str],
    city_name: str,
    latitude: float,
    longitude: float,
    elevation_m: float,
    weather_params: Dict[str, float],
) -> pd.DataFrame:
    """Predict PM2.5 across all 12 months for the selected city holding weather constant."""
    rows = []
    for m in range(1, 13):
        params_m = dict(weather_params)
        params_m["month"] = float(m)
        params_m["dayofyear"] = float(MID_MONTH_DAYOFYEAR[m])
        rows.append(
            build_feature_row(
                feature_columns,
                city_name,
                latitude,
                longitude,
                elevation_m,
                params_m,
            )
        )
    batch_df = pd.concat(rows, ignore_index=True)
    preds = model.predict(batch_df)
    return pd.DataFrame(
        {
            "Month": [MONTH_NAMES[m][:3] for m in range(1, 13)],
            "MonthNum": list(range(1, 13)),
            "Predicted PM2.5 (µg/m³)": np.round(preds, 2),
        }
    )


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def make_gauge_chart(pm25: float, color: str) -> go.Figure:
    max_axis = max(300.0, float(np.ceil(pm25 / 50.0) * 50.0))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pm25,
            number={
                "valueformat": ".2f",
                "suffix": " µg/m³",
                "font": {"size": 34, "color": "#f8fafc"},
            },
            title={
                "text": "Predicted PM2.5 Concentration",
                "font": {"size": 16, "color": "#f1f5f9"},
            },
            gauge={
                "axis": {
                    "range": [0, max_axis],
                    "tickwidth": 1,
                    "tickcolor": "#cbd5e1",
                    "tickfont": {"color": "#cbd5e1", "size": 11},
                },
                "bar": {"color": color, "thickness": 0.32},
                "bgcolor": "#0f172a",
                "borderwidth": 1,
                "bordercolor": "#475569",
                "steps": [
                    {"range": [0, 30], "color": "#16a34a"},
                    {"range": [30, 60], "color": "#65a30d"},
                    {"range": [60, 90], "color": "#ca8a04"},
                    {"range": [90, 120], "color": "#ea580c"},
                    {"range": [120, 250], "color": "#dc2626"},
                    {"range": [250, max_axis], "color": "#7f1d1d"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.8,
                    "value": pm25,
                },
            },
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=30, r=30, t=65, b=20),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#f8fafc"),
    )
    return fig


def make_seasonal_chart(seasonal_df: pd.DataFrame, current_month: int, city_name: str) -> go.Figure:
    colors = [
        "#38bdf8" if m == current_month else "#64748b"
        for m in seasonal_df["MonthNum"]
    ]
    max_val = float(seasonal_df["Predicted PM2.5 (µg/m³)"].max()) if not seasonal_df.empty else 100.0
    fig = go.Figure(
        go.Bar(
            x=seasonal_df["Month"],
            y=seasonal_df["Predicted PM2.5 (µg/m³)"],
            marker_color=colors,
            text=seasonal_df["Predicted PM2.5 (µg/m³)"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
            textfont=dict(color="#e2e8f0", size=11),
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Seasonal Sensitivity in {city_name} (Weather Held Constant)",
            font=dict(size=15, color="#f1f5f9"),
            x=0.02,
            xanchor="left",
        ),
        xaxis=dict(
            title="Month",
            title_font=dict(color="#cbd5e1"),
            tickfont=dict(color="#cbd5e1"),
            automargin=True,
        ),
        yaxis=dict(
            title="PM2.5 (µg/m³)",
            title_font=dict(color="#cbd5e1"),
            tickfont=dict(color="#cbd5e1"),
            gridcolor="#334155",
            range=[0, max(10.0, max_val * 1.18)],
            automargin=True,
        ),
        height=320,
        margin=dict(l=55, r=25, t=65, b=45),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#f8fafc"),
    )
    return fig


def make_feature_importance_chart(model, feature_columns: List[str], top_n: int = 12) -> go.Figure:
    importances = getattr(model, "feature_importances_", None)
    if importances is None or len(importances) != len(feature_columns):
        return go.Figure()

    imp_df = (
        pd.DataFrame({"Feature": feature_columns, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )
    fig = go.Figure(
        go.Bar(
            x=imp_df["Importance"],
            y=imp_df["Feature"],
            orientation="h",
            marker_color="#14b8a6",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Top {top_n} Random Forest Feature Importances",
            font=dict(size=15, color="#f1f5f9"),
            x=0.02,
            xanchor="left",
        ),
        xaxis=dict(
            title="Relative Importance",
            title_font=dict(color="#cbd5e1"),
            tickfont=dict(color="#cbd5e1"),
            gridcolor="#334155",
            automargin=True,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color="#e2e8f0"),
            automargin=True,
        ),
        height=380,
        margin=dict(l=25, r=25, t=65, b=45),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#f8fafc"),
    )
    return fig


def make_city_map(city_info: pd.DataFrame, selected_city: str) -> go.Figure:
    other_cities = city_info[city_info["city"] != selected_city]
    active_city = city_info[city_info["city"] == selected_city]

    fig = go.Figure()
    fig.add_trace(
        go.Scattermap(
            lon=other_cities["longitude"],
            lat=other_cities["latitude"],
            text=other_cities["city"],
            mode="markers",
            name="Other Cities (49)",
            marker=dict(size=8, color="#94a3b8", opacity=0.8),
            hovertemplate="<b>%{text}</b><br>Lat: %{lat:.2f}°N, Lon: %{lon:.2f}°E<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lon=active_city["longitude"],
            lat=active_city["latitude"],
            text=active_city["city"],
            mode="markers+text",
            textposition="top center",
            textfont=dict(size=13, color="#f8fafc"),
            name=f"Selected: {selected_city}",
            marker=dict(size=15, color="#ef4444"),
            hovertemplate="<b>%{text}</b><br>Lat: %{lat:.2f}°N, Lon: %{lon:.2f}°E<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Selected City Location (50-City Network)",
            font=dict(size=15, color="#f1f5f9"),
            x=0.02,
            xanchor="left",
        ),
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=22.0, lon=79.5),
            zoom=3.6,
        ),
        height=380,
        margin=dict(l=15, r=15, t=65, b=15),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#f8fafc"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.02,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(15, 23, 42, 0.75)",
            font=dict(color="#f8fafc", size=11),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>India PM2.5 Prediction Dashboard</h1>
            <p>Meteorological &amp; Geospatial Random Forest Estimator across 50 Indian Cities</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        feature_columns, city_info = load_metadata()
        model = load_model()
    except Exception as exc:
        st.error(f"Failed to load required model or metadata files: {exc}")
        st.stop()

    expected_features = getattr(model, "n_features_in_", len(feature_columns))
    if len(feature_columns) != expected_features:
        st.error(
            f"Feature schema mismatch: feature_columns.pkl has {len(feature_columns)} columns, "
            f"but model expects {expected_features}."
        )
        st.stop()

    cities_sorted = sorted(city_info["city"].dropna().astype(str).unique().tolist())
    default_idx = cities_sorted.index("Delhi") if "Delhi" in cities_sorted else 0

    # -----------------------------------------------------------------------
    # Sidebar: City & Meteorological Inputs
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Input Parameters")

        selected_city = st.selectbox(
            "Select Indian City (50 Cities)",
            options=cities_sorted,
            index=default_idx,
            help="Automatically populates latitude, longitude, elevation, and one-hot encoding.",
        )

        city_row = city_info[city_info["city"] == selected_city].iloc[0]
        lat = float(city_row["latitude"])
        lon = float(city_row["longitude"])
        elev = float(city_row["elevation_m"])

        st.caption(f"📍 Lat: {lat:.4f}° | Lon: {lon:.4f}° | Elev: {elev:.0f} m")
        st.divider()

        st.subheader("Calendar")
        if "input_month" not in st.session_state:
            st.session_state["input_month"] = 11
        if "input_dayofyear" not in st.session_state:
            st.session_state["input_dayofyear"] = MID_MONTH_DAYOFYEAR[11]

        def _sync_dayofyear_from_month() -> None:
            m = int(st.session_state["input_month"])
            st.session_state["input_dayofyear"] = MID_MONTH_DAYOFYEAR.get(m, 15)

        col_m, col_d = st.columns(2)
        with col_m:
            month = st.number_input(
                "Month (1–12)",
                min_value=1,
                max_value=12,
                step=1,
                key="input_month",
                on_change=_sync_dayofyear_from_month,
            )
        with col_d:
            dayofyear = st.number_input(
                "Day of Year (1–366)",
                min_value=1,
                max_value=366,
                step=1,
                key="input_dayofyear",
            )

        st.subheader("Meteorology")
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-30.0,
            max_value=55.0,
            value=22.5,
            step=0.5,
            help="Daily mean 2m air temperature (temperature_2m_mean).",
        )
        humidity = st.number_input(
            "Relative Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=62.0,
            step=1.0,
            help="Daily mean 2m relative humidity (relative_humidity_2m_mean).",
        )
        precipitation = st.number_input(
            "Precipitation (mm)",
            min_value=0.0,
            max_value=1000.0,
            value=0.0,
            step=0.5,
            help="Daily total precipitation (precipitation_sum).",
        )
        wind_speed = st.number_input(
            "Wind Speed (km/h)",
            min_value=0.0,
            max_value=250.0,
            value=8.5,
            step=0.5,
            help="Maximum 10m wind speed (wind_speed_10m_max).",
        )
        wind_direction = st.number_input(
            "Wind Direction (°)",
            min_value=0.0,
            max_value=360.0,
            value=290.0,
            step=5.0,
            help="Dominant 10m wind direction in degrees (0–360).",
        )
        shortwave_radiation = st.number_input(
            "Shortwave Radiation (MJ/m²)",
            min_value=0.0,
            max_value=45.0,
            value=15.5,
            step=0.5,
            help="Daily shortwave radiation sum (shortwave_radiation_sum).",
        )
        evapotranspiration = st.number_input(
            "Evapotranspiration (mm)",
            min_value=0.0,
            max_value=25.0,
            value=3.2,
            step=0.1,
            help="FAO reference evapotranspiration (et0_fao_evapotranspiration).",
        )

        wmo_options = list(WMO_WEATHER_CODES.keys())
        use_custom_wmo = st.checkbox("Enter custom WMO weather code", value=False)
        if use_custom_wmo:
            weather_code = st.number_input(
                "Weather Code (0–99)",
                min_value=0,
                max_value=99,
                value=1,
                step=1,
            )
        else:
            weather_code = st.selectbox(
                "Weather Code (WMO)",
                options=wmo_options,
                index=1,
                format_func=lambda c: WMO_WEATHER_CODES.get(c, str(c)),
            )

        predict_clicked = st.button("Predict PM2.5", type="primary", use_container_width=True)

    # -----------------------------------------------------------------------
    # Prediction Execution
    # -----------------------------------------------------------------------
    weather_params: Dict[str, float] = {
        "month": float(month),
        "dayofyear": float(dayofyear),
        "temperature_2m_mean": float(temperature),
        "precipitation_sum": float(precipitation),
        "relative_humidity_2m_mean": float(humidity),
        "wind_speed_10m_max": float(wind_speed),
        "wind_direction_10m_dominant": float(wind_direction),
        "shortwave_radiation_sum": float(shortwave_radiation),
        "et0_fao_evapotranspiration": float(evapotranspiration),
        "weather_code": float(weather_code),
    }

    if "last_prediction" not in st.session_state or predict_clicked:
        validation_errors = validate_inputs(weather_params)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
            st.stop()

        input_df = build_feature_row(
            feature_columns=feature_columns,
            city_name=selected_city,
            latitude=lat,
            longitude=lon,
            elevation_m=elev,
            weather_params=weather_params,
        )

        # Strict schema verification
        if list(input_df.columns) != feature_columns or input_df.shape != (1, 63):
            st.error("Internal feature alignment error: input vector does not match the 63 training columns.")
            st.stop()

        pred_value = float(model.predict(input_df)[0])
        pred_value = max(0.0, pred_value)
        seasonal_df = build_seasonal_profile(
            model=model,
            feature_columns=feature_columns,
            city_name=selected_city,
            latitude=lat,
            longitude=lon,
            elevation_m=elev,
            weather_params=weather_params,
        )

        st.session_state["last_prediction"] = {
            "pm25": pred_value,
            "city": selected_city,
            "lat": lat,
            "lon": lon,
            "elev": elev,
            "month": int(month),
            "dayofyear": int(dayofyear),
            "input_df": input_df,
            "seasonal_df": seasonal_df,
        }

    result = st.session_state["last_prediction"]
    pm25_val = result["pm25"]
    category, cat_color, health_note = classify_pm25(pm25_val)

    # -----------------------------------------------------------------------
    # Metric Cards Row
    # -----------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Predicted PM2.5</div>
                <div class="metric-value" style="color: {cat_color};">{pm25_val:.2f} µg/m³</div>
                <div class="metric-sub">{result["city"]} • {MONTH_NAMES[result["month"]]} (Day {result["dayofyear"]})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Indicative Air Quality Band</div>
                <div class="metric-value" style="color: {cat_color};">{category}</div>
                <div class="metric-sub">{health_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Coordinates</div>
                <div class="metric-value">{result["lat"]:.2f}°N, {result["lon"]:.2f}°E</div>
                <div class="metric-sub">Auto-fetched from city_info.pkl</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">City Elevation</div>
                <div class="metric-value">{result["elev"]:.0f} m</div>
                <div class="metric-sub">63-feature OHE vector verified</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # -----------------------------------------------------------------------
    # Charts Row 1: Gauge + Seasonal Profile
    # -----------------------------------------------------------------------
    chart_col1, chart_col2 = st.columns([1, 1.4])
    with chart_col1:
        st.plotly_chart(make_gauge_chart(pm25_val, cat_color), use_container_width=True)
    with chart_col2:
        st.plotly_chart(
            make_seasonal_chart(result["seasonal_df"], result["month"], result["city"]),
            use_container_width=True,
        )

    # -----------------------------------------------------------------------
    # Charts Row 2: City Map + Feature Importance
    # -----------------------------------------------------------------------
    chart_col3, chart_col4 = st.columns([1, 1.2])
    with chart_col3:
        st.plotly_chart(make_city_map(city_info, result["city"]), use_container_width=True)
    with chart_col4:
        st.plotly_chart(make_feature_importance_chart(model, feature_columns), use_container_width=True)

    # -----------------------------------------------------------------------
    # Expandable Feature Vector Inspector
    # -----------------------------------------------------------------------
    with st.expander("Inspect Exact 63-Feature Model Input Vector"):
        st.caption(f"Shape: {result['input_df'].shape} | Column order matches feature_columns.pkl")
        st.dataframe(result["input_df"], use_container_width=True)

    # -----------------------------------------------------------------------
    # Mandatory Disclaimer
    # -----------------------------------------------------------------------
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Data Disclaimer:</strong> The air-quality training values used by this model are
            <strong>CAMS (Copernicus Atmosphere Monitoring Service) model estimates</strong>, not direct
            CPCB (Central Pollution Control Board) ground monitoring-station readings. Predictions are
            intended for exploratory and analytical use only.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
