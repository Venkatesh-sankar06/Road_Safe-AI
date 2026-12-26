import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Road safe AI",
    page_icon="🚗",
    layout="wide"
)

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: #F4F7F2;
    color: #24352B;
}

/* Main Title */
h1 {
    color: #176B45 !important;
    text-align: center;
    font-size: 42px !important;
    font-weight: 800 !important;
}

/* Headings */
h2, h3 {
    color: #176B45 !important;
    font-weight: 700 !important;
}

/* Text */
p, label {
    color: #35483C !important;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #D5E5D8;
    box-shadow: 0 4px 14px rgba(23, 107, 69, 0.08);
}

/* Buttons */
.stButton > button {
    background: #E88736;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: #C96D21;
    color: white;
    border: none;
}

/* Input Fields */
.stNumberInput input {
    background: #FFFFFF;
    color: #24352B;
    border-radius: 8px;
}

.stSelectbox div[data-baseweb="select"] {
    background: #FFFFFF;
    border-radius: 8px;
}

/* Section Dividers */
hr {
    border-color: #B7D4BD;
}

/* Success Messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


model = joblib.load("roadsafe_model.pkl")
st.title(" 🚗 Roadsafe AI")
st.subheader("AI - based Road Safety Severity Prediction")
st.write("""
         Road safety AI predicts accident severity based on Road condition, Weather condition and Traffic factors
         This application uses a Machine learning model to estimate accident severity.
         """)

st.divider()
st.header("Project overview")
col1,col2,col3 = st.columns(3)
with col1:
    st.metric("project","Roadsafe AI")
with col2:
    st.metric("ML Task","Classification")
with col3:
    st.metric("Model","ML model")
st.divider()
st.header("Accident Severity Prediction")
st.write("Enter the required details below to predict accident severity")

st.divider()
st.subheader("Road Condition")
col1,col2= st.columns(2)
with col1:
    distance = st.number_input("Distance(mi)",min_value=0.0,value=70.0)
with col2:
    temperature=st.number_input("Temperature(F)",value=70.0)

st.subheader("Weather Condition")
col1,col2 = st.columns(2)
with col1:
    humidity = st.number_input("Humidity(%)",min_value=0,max_value=100,value=50)
with col2:
    visiblity = st.number_input("Visiblity(mi)",min_value=0.0,value=10.0)
wind_speed=st.number_input("Wind Speed(mph)",min_value=0.0,value=5.0)

st.header("Time Condition")
col1,col2,col3 = st.columns(3)
with col1:
    start_hour=st.slider("Start Hour",0,23,12)
with col2:
    start_day = st.slider("Start Day",1,31,15)
with col3:
    start_month =st.slider("Start Month",1,12,6)

st.divider()
st.header("Road Infrastructure")
col1,col2,col3 = st.columns(3)
with col1:
    Amenity = st.selectbox("Amenity",[0,1])
    bump = st.selectbox("Bump",[0,1])
with col2:
    crossing = st.selectbox("Crossing",[0,1])
    junction = st.selectbox("Junction",[0,1])
with col3:
    railway = st.selectbox("Railway",[0,1])
    station = st.selectbox("Station",[0,1])

st.header("Traffic Conditions")
col1,col2=st.columns(2)
with col1:
    stop = st.selectbox("Stop",[0,1])
    traffic_signal = st.selectbox("Traffic Signal",[0,1])
with col2:
    traffic_calming = st.selectbox("Traffic Calming",[0,1])
    turning_loop = st.selectbox("Turning Loop",[0,1])

st.divider()
st.header("Model verification")
features_data = pd.read_csv("roadsafe_features.csv")
features_columns = features_data.drop(columns=["Severity"]).columns.tolist()
st.write("Total features :",len(features_columns))
with st.expander("View Model Features"):
    for column in features_columns:
        st.write(".",column)

st.divider()
st.subheader("Location Details")
col1, col2 = st.columns(2)
with col1:
    start_lat = st.number_input("Start Latitude",value=30.0)
with col2:
    start_lng = st.number_input("Start Longitude",value=-90.0)
st.subheader("🚧 Additional Road Conditions")
col1, col2, col3 = st.columns(3)
with col1:
    give_way = st.selectbox("Give Way", [0, 1])

with col2:
    no_exit = st.selectbox("No Exit", [0, 1])

with col3:
    roundabout = st.selectbox("Roundabout", [0, 1])
st.subheader("Sunrise / Sunset")
sunrise_sunset = st.selectbox(
    "Time of Day",
    ["Day", "Night"]
)
st.subheader("🌧️ Weather Condition")
weather_condition = st.selectbox(
    "Select Weather",
    [
        "Clear",
        "Cloudy",
        "Drizzle",
        "Fog",
        "Haze",
        "Heavy Rain",
        "Light Drizzle",
        "Light Freezing Drizzle",
        "Light Freezing Fog",
        "Light Freezing Rain",
        "Light Haze",
        "Light Rain",
        "Light Rain Showers",
        "Light Snow",
        "Mist",
        "Mostly Cloudy",
        "Overcast",
        "Partly Cloudy",
        "Patches of Fog",
        "Rain",
        "Scattered Clouds",
        "Shallow Fog",
        "Smoke",
        "Snow"
    ]
)
# Prepare input data for prediction

st.divider()
st.header("📋 Preparing Model Input")

# Create a copy with exact training feature columns
input_data = features_data.drop(
    columns=["Severity"]
).iloc[[0]].copy()

# Update numerical inputs
input_data["Start_Lat"] = start_lat
input_data["Start_Lng"] = start_lng
input_data["Distance(mi)"] = distance
input_data["Temperature(F)"] = temperature
input_data["Humidity(%)"] = humidity
input_data["Visibility(mi)"] = visiblity
input_data["Wind_Speed(mph)"] = wind_speed
input_data["Start_hrs"] = start_hour
input_data["Start_day"] = start_day
input_data["Start_month"] = start_month
input_data["Amenity"] = Amenity
input_data["Bump"] = bump
input_data["Crossing"] = crossing
input_data["Give_Way"] = give_way
input_data["Junction"] = junction
input_data["No_Exit"] = no_exit
input_data["Railway"] = railway
input_data["Roundabout"] = roundabout
input_data["Station"] = station
input_data["Stop"] = stop
input_data["Traffic_Calming"] = traffic_calming
input_data["Traffic_Signal"] = traffic_signal
input_data["Turning_Loop"] = turning_loop

weather_columns = [
    col for col in input_data.columns
    if col.startswith("Weather_Condition_")
]

for col in weather_columns:
    input_data[col] = 0

weather_column = "Weather_Condition_" + weather_condition

if weather_column in input_data.columns:
    input_data[weather_column] = 1

st.success("Input DataFrame created!")
st.write("Input Shape:", input_data.shape)

st.divider()

st.header("🚗 Predict Accident Severity")

if st.button("Predict Severity", type="primary"):

    # Predict using trained ML model
    prediction = model.predict(input_data)

    # Display prediction
    st.success(
        f"Predicted Accident Severity: {prediction[0]}"
    )

    st.info(
        "Prediction generated successfully using the trained ML model."
    )

    severity = int(prediction[0])

    severity_names = {
        1: "Low Severity",
        2: "Moderate Severity",
        3: "High Severity",
        4: "Severe Accident"
    }

    result = severity_names.get(
        severity,
        "Unknown Severity"
    )

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Severity",
        value=f"Level {severity}"
    )

    st.success(f"Accident Risk: {result}")