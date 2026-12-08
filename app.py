
import streamlit as st
import pandas as pd
import requests
import calendar
from datetime import datetime
from zoneinfo import ZoneInfo
from streamlit_searchbox import st_searchbox
from concurrent.futures import ThreadPoolExecutor
import joblib
import numpy as np


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Krishi Kalyan AI",
    page_icon="🌾",
    layout="centered"
)


# =====================================================
# LOCAL CROP MODEL
# =====================================================

@st.cache_resource(show_spinner=False)
def load_crop_model():
    return joblib.load("models/crop_model.pkl")


def predict_crop_local(n, p, k, temperature, humidity, ph, rainfall):

    model = load_crop_model()

    input_data = pd.DataFrame(
        [[
            float(n),
            float(p),
            float(k),
            float(temperature),
            float(humidity),
            float(ph),
            float(rainfall)
        ]],
        columns=[
            "Nitrogen",
            "Phosphorous",
            "Potassium",
            "Temperature",
            "Humidity",
            "PH",
            "Rainfall"
        ]
    )

    probabilities = model.predict_proba(input_data)[0]

    top_indices = np.argsort(probabilities)[::-1][:2]

    top_2_predictions = []

    for index in top_indices:
        top_2_predictions.append({
            "crop": str(model.classes_[index]),
            "probability": float(probabilities[index])
        })

    return {
        "top_2_predictions": top_2_predictions
    }


# =====================================================
# LOCATION SEARCH
# =====================================================

# Fast suggestions for single-character searches

POPULAR_LOCATIONS = [
    ("Agra", "Uttar Pradesh", 27.1767, 78.0081),
    ("Ahmedabad", "Gujarat", 23.0225, 72.5714),
    ("Amritsar", "Punjab", 31.6340, 74.8723),
    ("Bengaluru", "Karnataka", 12.9716, 77.5946),
    ("Bhopal", "Madhya Pradesh", 23.2599, 77.4126),
    ("Chandigarh", "Chandigarh", 30.7333, 76.7794),
    ("Chennai", "Tamil Nadu", 13.0827, 80.2707),
    ("Dehradun", "Uttarakhand", 30.3165, 78.0322),
    ("Delhi", "Delhi", 28.6139, 77.2090),
    ("Gurugram", "Haryana", 28.4595, 77.0266),
    ("Hyderabad", "Telangana", 17.3850, 78.4867),
    ("Jaipur", "Rajasthan", 26.9124, 75.7873),
    ("Jalandhar", "Punjab", 31.3260, 75.5762),
    ("Kanpur", "Uttar Pradesh", 26.4499, 80.3319),
    ("Kolkata", "West Bengal", 22.5726, 88.3639),
    ("Lucknow", "Uttar Pradesh", 26.8467, 80.9462),
    ("Ludhiana", "Punjab", 30.9010, 75.8573),
    ("Mumbai", "Maharashtra", 19.0760, 72.8777),
    ("Nagpur", "Maharashtra", 21.1458, 79.0882),
    ("Panipat", "Haryana", 29.3909, 76.9635),
    ("Patna", "Bihar", 25.5941, 85.1376),
    ("Pune", "Maharashtra", 18.5204, 73.8567),
    ("Surat", "Gujarat", 21.1702, 72.8311),
    ("Varanasi", "Uttar Pradesh", 25.3176, 82.9739)
]


@st.cache_data(ttl=3600, show_spinner=False)
def search_location(searchterm):

    if not searchterm:
        return []

    searchterm = searchterm.strip()
    if not searchterm:
        return []

    # Single-character suggestions from local list
    if len(searchterm) == 1:

        matches = [
            place for place in POPULAR_LOCATIONS
            if place[0].lower().startswith(searchterm.lower())
        ]

        return [
            (
                f"{name}, {state}, India",
                {
                    "name": name,
                    "admin1": state,
                    "latitude": latitude,
                    "longitude": longitude
                }
            )
            for name, state, latitude, longitude in matches[:8]
        ]

    # Original Open-Meteo search for 2+ characters

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": searchterm,
        "count": 8,
        "language": "en",
        "countryCode": "IN",
        "format": "json"
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=5
        )

        response.raise_for_status()

        locations = response.json().get("results", [])

        return [
            (
                f"{place['name']}, "
                f"{place.get('admin1', '')}, India",
                place
            )
            for place in locations
        ]

    except requests.exceptions.RequestException:
        return []


# =====================================================
# WEATHER DATA AND SEASON DETECTION
# =====================================================

def get_current_season():

    month = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).month

    if month in [6, 7, 8, 9, 10]:
        return "Kharif"

    elif month in [11, 12, 1, 2]:
        return "Rabi"

    else:
        return "Zaid"


@st.cache_data(ttl=86400, show_spinner=False)
def get_weather_data(latitude, longitude, season):

    current_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    )

    current_year = current_date.year
    current_month = current_date.month

    # Determine season starting year

    if season == "Rabi":

        if current_month in [11, 12]:
            season_start_year = current_year
        else:
            season_start_year = current_year - 1

    else:
        season_start_year = current_year

    # Fetch weather for one historical season

    def fetch_year_weather(year):

        if season == "Kharif":

            start_date = f"{year}-06-01"
            end_date = f"{year}-10-31"

        elif season == "Rabi":

            start_date = f"{year}-11-01"

            last_day = calendar.monthrange(
                year + 1, 2
            )[1]

            end_date = f"{year + 1}-02-{last_day:02d}"

        else:

            start_date = f"{year}-03-01"
            end_date = f"{year}-05-31"

        url = "https://archive-api.open-meteo.com/v1/archive"

        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "daily": [
                "temperature_2m_mean",
                "relative_humidity_2m_mean",
                "precipitation_sum"
            ],
            "timezone": "Asia/Kolkata"
        }

        try:

            response = requests.get(
                url,
                params=params,
                timeout=25
            )

            response.raise_for_status()

            daily = response.json()["daily"]

            temperatures = pd.Series(
                daily["temperature_2m_mean"],
                dtype="float64"
            )

            humidity = pd.Series(
                daily["relative_humidity_2m_mean"],
                dtype="float64"
            )

            rainfall = pd.Series(
                daily["precipitation_sum"],
                dtype="float64"
            )

            result = {
                "temperature": temperatures.mean(),
                "humidity": humidity.mean(),
                "rainfall": rainfall.sum(min_count=1)
            }

            if any(pd.isna(v) for v in result.values()):
                return None

            return result

        except (
            requests.exceptions.RequestException,
            KeyError,
            TypeError,
            ValueError
        ):

            return None

    # Previous four completed seasons

    years = list(
        range(
            season_start_year - 4,
            season_start_year
        )
    )

    # Fetch all four years simultaneously

    with ThreadPoolExecutor(max_workers=4) as executor:

        weather_values = list(
            executor.map(fetch_year_weather, years)
        )

    # Check API responses

    weather_values = [
        value for value in weather_values
        if value is not None
    ]

# Require at least 3 successful years

    if len(weather_values) < 3:
        return None

    # Calculate averages

    temperature_values = [
        x["temperature"] for x in weather_values
    ]

    humidity_values = [
        x["humidity"] for x in weather_values
    ]

    rainfall_values = [
        x["rainfall"] for x in weather_values
    ]

    return {

    "temperature": round(
        sum(temperature_values) / len(weather_values), 2
    ),

    "humidity": round(
        sum(humidity_values) / len(weather_values), 2
    ),

    "rainfall": round(
        sum(rainfall_values) / len(weather_values), 2
    )
}


# =====================================================
# CROP LOCAL NAMES
# =====================================================

crop_names = {

    "apple": "Apple",
    "banana": "Banana",
    "barley": "Barley (Jau)",
    "blackgram": "Black Gram (Urad Dal)",
    "chickpea": "Chickpea (Chana)",
    "coconut": "Coconut (Nariyal)",
    "coffee": "Coffee",
    "cotton": "Cotton (Kapas)",
    "grapes": "Grapes (Angoor)",
    "groundnut": "Groundnut (Moongfali)",
    "jute": "Jute",
    "kidneybeans": "Kidney Beans (Rajma)",
    "lentil": "Lentil (Masoor Dal)",
    "maize": "Maize (Makka)",
    "mango": "Mango",
    "mothbeans": "Moth Beans (Matki)",
    "mungbean": "Mung Bean (Moong Dal)",
    "muskmelon": "Muskmelon (Kharbooja)",
    "mustard": "Mustard (Sarson)",
    "orange": "Orange (Santra)",
    "papaya": "Papaya",
    "pearl_millet": "Pearl Millet (Bajra)",
    "pigeonpeas": "Pigeon Peas (Arhar Dal)",
    "pomegranate": "Pomegranate (Anar)",
    "rice": "Paddy (Dhaan)",
    "sesame": "Sesame (Til)",
    "sorghum": "Sorghum (Jowar)",
    "soybean": "Soybean",
    "watermelon": "Watermelon (Tarbooz)",
    "wheat": "Wheat (Gehu)"
}


def get_crop_name(crop):

    crop = str(crop).strip().lower()

    return crop_names.get(
        crop,
        crop.replace("_", " ").title()
    )


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {

    background:
    linear-gradient(
        rgba(255,255,255,0.76),
        rgba(255,255,255,0.76)
    ),
    url("https://img.magnific.com/free-photo/nature-product-backdrop-farm-sunlight_53876-147920.jpg");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;

}

[data-testid="stHeader"] {
    background: transparent;
}

.main .block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #2d6a4f;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.75);
    padding: 12px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown(
    """
    <h1 style="
        text-align:center;
        color:#2d6a4f;
    ">
        🌾 Krishi Kalyan AI
    </h1>

    <p style="
        text-align:center;
        font-size:16px;
        color:#1b4332;
    ">
        AI-Based Smart Crop Recommendation System
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# LOCATION INPUT
# =====================================================

st.subheader("📍 Select Your Location")

selected_place = st_searchbox(
    search_function=search_location,
    placeholder="Search city or district...",
    label="",
    key="location_search",
    debounce=150,
    style_overrides={
        "searchbox": {
            "optionEmpty": "hidden",
            "menuList": {
                "backgroundColor": "transparent",
                "padding": 0
            }
        }
    }
)


# =====================================================
# WEATHER INITIALIZATION
# =====================================================

if "temperature_input" not in st.session_state:
    st.session_state["temperature_input"] = 25.0

if "humidity_input" not in st.session_state:
    st.session_state["humidity_input"] = 50.0

if "rainfall_input" not in st.session_state:
    st.session_state["rainfall_input"] = 100.0


if selected_place:

    latitude = selected_place["latitude"]
    longitude = selected_place["longitude"]

    season = get_current_season()

    location_key = (latitude, longitude, season)

    st.write(
        f" **Selected Location:** {selected_place['name']}, "
        f"{selected_place.get('admin1', '')}"
    )

    st.info(
        f"🌾 Current Agricultural Season: {season}"
    )

    if st.session_state.get("weather_location") != location_key:

        with st.spinner(
            f"Fetching {season} seasonal weather data..."
        ):

            weather = get_weather_data(
                latitude,
                longitude,
                season
            )

        if weather:

            st.session_state["temperature_input"] = (
                weather["temperature"]
            )

            st.session_state["humidity_input"] = (
                weather["humidity"]
            )

            st.session_state["rainfall_input"] = (
                weather["rainfall"]
            )

            st.session_state["weather_location"] = location_key

            st.success(
                "🌾 Weather data updated successfully!"
            )

        else:

            st.warning(
                "Weather data unavailable. "
                "You can enter the values manually."
            )


# =====================================================
# WEATHER INPUTS
# =====================================================

st.subheader("🌦️ Climate Conditions")

col1, col2 = st.columns(2)

with col1:

    temperature = st.number_input(
        "🌡️ Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        key="temperature_input"
    )

with col2:

    humidity = st.number_input(
        "💧 Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        key="humidity_input"
    )

rainfall = st.number_input(
    "🌧️ Rainfall (mm)",
    min_value=0.0,
    max_value=2000.0,
    key="rainfall_input"
)


# =====================================================
# SOIL INPUTS
# =====================================================

st.subheader("🌱 Soil Nutrient Details")

col1, col2 = st.columns(2)

with col1:

    nitrogen = st.number_input(
        "🌿 Nitrogen (N) (kg/ha)",
        min_value=0,
        max_value=200,
        value=50
    )

    phosphorous = st.number_input(
        "🌸 Phosphorus (P) (kg/ha)",
        min_value=0,
        max_value=200,
        value=50
    )

with col2:

    potassium = st.number_input(
        "⚡ Potassium (K) (kg/ha)",
        min_value=0,
        max_value=200,
        value=50
    )

    ph = st.number_input(
        "⚗️ Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5,
        step=0.1
    )


st.divider()


# =====================================================
# PREDICTION
# =====================================================

if st.button(
    "🚀 Find Best Crop",
    use_container_width=True,
    type="primary"
):

    try:

        with st.spinner("Finding suitable crops..."):

            crop_response = predict_crop_local(
                nitrogen,
                phosphorous,
                potassium,
                temperature,
                humidity,
                ph,
                rainfall
            )

            crop_results = crop_response["top_2_predictions"]

            # First and second ranked crops

            best_crop = crop_results[0]
            second_crop = crop_results[1]

            best_name = get_crop_name(best_crop["crop"])
            second_name = get_crop_name(second_crop["crop"])

        st.markdown(
            "<h2 style='text-align:center;'>🌱 Crop Recommendations</h2>",
            unsafe_allow_html=True
        )

        # ================= BEST CROP =================

        st.success("🏆 BEST RECOMMENDED CROP")

        st.markdown(
            f"""
            <div style="
                background:#d9f3df;
                padding:25px;
                border-radius:16px;
                text-align:center;
                color:#14532d;
                border:2px solid #86c99a;
            ">
                <h1 style="color:#14532d;font-size:34px;">
                    {best_name}
                </h1>
                <h3 style="color:#166534;">
                    Recommended Crop
                </h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ================= SECOND CROP =================

        st.subheader("🌱 Alternative Crop")

        with st.container(border=True):

            st.markdown(f"🥈 **{second_name}**")

        # ================= DISCLAIMER =================

        st.info(
            "Krishi Kalyan AI provides crop recommendations "
            "based on machine learning predictions. Actual "
            "crop suitability may vary depending on local "
            "soil, weather, water availability and farming "
            "conditions. Consult local agricultural experts "
            "before making cultivation decisions."
        )


    except Exception as e:

        st.error("Prediction could not be completed.")
        st.exception(e)


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <p style="
        text-align:center;
        color:#52796f;
        font-size:13px;
        margin-top:30px;
    ">
        🌾 Krishi Kalyan AI | Smart Farming with Artificial Intelligence
    </p>
    """,
    unsafe_allow_html=True
)
