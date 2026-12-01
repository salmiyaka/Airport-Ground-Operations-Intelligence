
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Airport Ground Operations Intelligence",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "ml" / "flight_delay_model.pkl"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0e1628;
        color: white;
    }

    [data-testid="stSidebar"] {
        background-color: #17243a;
    }

    [data-testid="stMetric"] {
        background-color: #1c2d46;
        padding: 18px;
        border-radius: 12px;
    }

    h1, h2, h3 {
        color: #65c7f7;
    }

    .main-title {
        font-size: 34px;
        font-weight: bold;
        color: #65c7f7;
    }

    .subtitle {
        color: #c5d3e5;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    files = {
        "airline": "airline_delay_analysis.csv",
        "airport": "airport_taxi_analysis.csv",
        "monthly": "monthly_delay_analysis.csv",
        "weekly": "weekly_delay_analysis.csv",
        "severity": "delay_severity_analysis.csv"
    }

    data = {}

    for key, filename in files.items():

        file_path = OUTPUT_DIR / filename

        if file_path.exists():
            data[key] = pd.read_csv(file_path)
        else:
            data[key] = pd.DataFrame()

    return data


@st.cache_resource
def load_model():

    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    return None


data = load_data()
model = load_model()

airline_df = data["airline"]
airport_df = data["airport"]
monthly_df = data["monthly"]
weekly_df = data["weekly"]
severity_df = data["severity"]


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def find_column(df, possible_names):

    for name in possible_names:
        if name in df.columns:
            return name

    return None


def show_download_button(df, filename, key):

    if not df.empty:
        st.download_button(
            label="⬇️ Download CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv",
            key=key
        )


def show_missing_message(df, section_name):

    if df.empty:
        st.warning(
            f"No data found for {section_name}. "
            "Please check the corresponding CSV file in outputs."
        )
        return True

    return False


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<p class="main-title">✈️ Airport Ground Operations Intelligence</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">2015 Flight Dataset | Flight Delay Analysis, '
    'Taxi-Time Efficiency & Operational Bottleneck Detection</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Filters")

airline_col = find_column(
    airline_df,
    ["AIRLINE", "Airline", "Airline_Code"]
)

airline_options = ["All Airlines"]

if airline_col:
    airline_options += sorted(
        airline_df[airline_col].dropna().astype(str).unique().tolist()
    )

selected_airline = st.sidebar.selectbox(
    "Select Airline",
    airline_options
)

selected_month = st.sidebar.selectbox(
    "Select Month",
    ["All Months"] + list(range(1, 13))
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Use these filters to explore the available flight operations data."
)


# --------------------------------------------------
# FILTER AIRLINE DATA
# --------------------------------------------------

filtered_airline = airline_df.copy()

if not filtered_airline.empty and airline_col:
    if selected_airline != "All Airlines":
        filtered_airline = filtered_airline[
            filtered_airline[airline_col].astype(str) == selected_airline
        ]


# --------------------------------------------------
# KPI OVERVIEW
# --------------------------------------------------

st.header("📊 Flight Operations Overview")

total_flights = 0
average_arrival_delay = 0
average_taxi_out = 0
airlines_analyzed = 0

if not airline_df.empty:

    total_col = find_column(
        airline_df,
        ["Total_Flights", "TOTAL_FLIGHTS", "Total Flights"]
    )

    delay_col = find_column(
        airline_df,
        ["Average_Arrival_Delay", "AVG_ARRIVAL_DELAY"]
    )

    if total_col:
        total_flights = pd.to_numeric(
            airline_df[total_col], errors="coerce"
        ).sum()

    if delay_col and total_col:
        weights = pd.to_numeric(
            airline_df[total_col], errors="coerce"
        )
        delays = pd.to_numeric(
            airline_df[delay_col], errors="coerce"
        )

        valid = delays.notna() & weights.notna() & (weights > 0)

        if valid.any():
            average_arrival_delay = (
                (delays[valid] * weights[valid]).sum()
                / weights[valid].sum()
            )

    airlines_analyzed = (
        airline_df[airline_col].nunique()
        if airline_col else len(airline_df)
    )

if not airport_df.empty:

    taxi_out_total_col = "Taxi_Out_Total"
    taxi_out_flights_col = "Taxi_Out_Flights"

    if (
        taxi_out_total_col in airport_df.columns
        and taxi_out_flights_col in airport_df.columns
    ):

        taxi_total = pd.to_numeric(
            airport_df[taxi_out_total_col], errors="coerce"
        ).sum()

        taxi_flights = pd.to_numeric(
            airport_df[taxi_out_flights_col], errors="coerce"
        ).sum()

        if taxi_flights > 0:
            average_taxi_out = taxi_total / taxi_flights


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Flights",
    f"{total_flights:,.0f}"
)

col2.metric(
    "Average Arrival Delay",
    f"{average_arrival_delay:.2f} min"
)

col3.metric(
    "Average Taxi-Out",
    f"{average_taxi_out:.2f} min"
)

col4.metric(
    "Airlines Analyzed",
    f"{airlines_analyzed}"
)

st.divider()


# --------------------------------------------------
# 1. AIRLINE PERFORMANCE ANALYSIS
# --------------------------------------------------

st.header("✈️ Airline Performance Analysis")

if not show_missing_message(airline_df, "Airline Analysis"):

    chart_col = find_column(
        filtered_airline,
        ["Average_Arrival_Delay", "AVG_ARRIVAL_DELAY"]
    )

    name_col = find_column(
        filtered_airline,
        ["Airline_Name", "AIRLINE_NAME", "AIRLINE"]
    )

    if chart_col and name_col and not filtered_airline.empty:

        chart_data = filtered_airline[
            [name_col, chart_col]
        ].copy()

        chart_data[chart_col] = pd.to_numeric(
            chart_data[chart_col], errors="coerce"
        )

        chart_data = chart_data.dropna()

        st.subheader("Average Arrival Delay by Airline")

        st.bar_chart(
            chart_data.set_index(name_col)[chart_col]
        )

    else:
        st.warning("Required airline chart columns were not found.")

    st.subheader("Airline Performance Details")

    st.dataframe(
        filtered_airline,
        use_container_width=True,
        hide_index=True
    )

    show_download_button(
        filtered_airline,
        "airline_delay_analysis.csv",
        "download_airline"
    )

st.divider()


# --------------------------------------------------
# 2. AIRPORT TAXI-TIME ANALYSIS
# --------------------------------------------------

st.header("🛫 Airport Taxi-Time Analysis")

if not show_missing_message(airport_df, "Airport Taxi Analysis"):

    required_columns = [
        "Airport_Key",
        "Average_Taxi_Out",
        "Average_Taxi_In"
    ]

    if all(col in airport_df.columns for col in required_columns):

        taxi_data = airport_df.copy()

        taxi_data["Airport_Key"] = (
            taxi_data["Airport_Key"].astype(str)
        )

        taxi_data["Average_Taxi_Out"] = pd.to_numeric(
            taxi_data["Average_Taxi_Out"], errors="coerce"
        )

        taxi_data["Average_Taxi_In"] = pd.to_numeric(
            taxi_data["Average_Taxi_In"], errors="coerce"
        )

        airport_options = ["All Airports"] + sorted(
            taxi_data["Airport_Key"].dropna().unique().tolist()
        )

        selected_airport = st.selectbox(
            "Select Airport",
            airport_options,
            key="taxi_airport_filter"
        )

        if selected_airport != "All Airports":

            taxi_data = taxi_data[
                taxi_data["Airport_Key"] == selected_airport
            ]

        st.subheader("Taxi-Out vs Taxi-In Time")

        chart_data = taxi_data[
            [
                "Airport_Key",
                "Average_Taxi_Out",
                "Average_Taxi_In"
            ]
        ].dropna()

        if not chart_data.empty:

            st.bar_chart(
                chart_data.set_index("Airport_Key"),
                use_container_width=True
            )

        else:
            st.warning("No taxi-time records available for this selection.")

        st.subheader("Airport Taxi-Time Details")

        st.dataframe(
            taxi_data,
            use_container_width=True,
            hide_index=True
        )

        show_download_button(
            taxi_data,
            "airport_taxi_analysis.csv",
            "download_airport"
        )

    else:
        st.error(
            "Expected columns are missing from airport_taxi_analysis.csv. "
            "Please check its column names."
        )

st.divider()


# --------------------------------------------------
# 3. MONTHLY ARRIVAL DELAY ANALYSIS
# --------------------------------------------------

st.header("📅 Monthly Arrival Delay Analysis")

if not show_missing_message(monthly_df, "Monthly Analysis"):

    month_col = find_column(
        monthly_df,
        ["MONTH", "Month"]
    )

    monthly_delay_col = find_column(
        monthly_df,
        ["Average_Arrival_Delay", "AVG_ARRIVAL_DELAY"]
    )

    if month_col and monthly_delay_col:

        monthly_data = monthly_df.copy()

        monthly_data[month_col] = pd.to_numeric(
            monthly_data[month_col], errors="coerce"
        )

        monthly_data[monthly_delay_col] = pd.to_numeric(
            monthly_data[monthly_delay_col], errors="coerce"
        )

        if selected_month != "All Months":

            monthly_data = monthly_data[
                monthly_data[month_col] == selected_month
            ]

        monthly_data = monthly_data.dropna(
            subset=[month_col, monthly_delay_col]
        )

        month_names = {
            1: "January", 2: "February", 3: "March",
            4: "April", 5: "May", 6: "June",
            7: "July", 8: "August", 9: "September",
            10: "October", 11: "November", 12: "December"
        }

        monthly_data["Month_Name"] = monthly_data[
            month_col
        ].map(month_names)

        st.subheader("Average Arrival Delay by Month")

        if not monthly_data.empty:

            st.bar_chart(
                monthly_data.set_index("Month_Name")[
                    monthly_delay_col
                ]
            )

            st.dataframe(
                monthly_data,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No monthly records for this filter.")

        show_download_button(
            monthly_data,
            "monthly_delay_analysis.csv",
            "download_monthly"
        )

    else:
        st.warning("Monthly CSV column names do not match the expected fields.")

st.divider()


# --------------------------------------------------
# 4. WEEKLY ARRIVAL DELAY ANALYSIS
# --------------------------------------------------

st.header("📆 Weekly Arrival Delay Analysis")

if not show_missing_message(weekly_df, "Weekly Analysis"):

    weekday_col = find_column(
        weekly_df,
        ["DAY_OF_WEEK", "Day_of_Week", "DAY"]
    )

    weekly_delay_col = find_column(
        weekly_df,
        ["Average_Arrival_Delay", "AVG_ARRIVAL_DELAY"]
    )

    if weekday_col and weekly_delay_col:

        weekly_data = weekly_df.copy()

        weekly_data[weekday_col] = pd.to_numeric(
            weekly_data[weekday_col], errors="coerce"
        )

        weekly_data[weekly_delay_col] = pd.to_numeric(
            weekly_data[weekly_delay_col], errors="coerce"
        )

        weekday_names = {
            1: "Monday",
            2: "Tuesday",
            3: "Wednesday",
            4: "Thursday",
            5: "Friday",
            6: "Saturday",
            7: "Sunday"
        }

        weekly_data["Weekday_Name"] = weekly_data[
            weekday_col
        ].map(weekday_names)

        weekly_data = weekly_data.dropna(
            subset=["Weekday_Name", weekly_delay_col]
        )

        weekly_data["Weekday_Name"] = pd.Categorical(
            weekly_data["Weekday_Name"],
            categories=[
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ],
            ordered=True
        )

        weekly_data = weekly_data.sort_values("Weekday_Name")

        st.subheader("Average Arrival Delay by Weekday")

        if not weekly_data.empty:

            st.bar_chart(
                weekly_data.set_index("Weekday_Name")[
                    weekly_delay_col
                ]
            )

            st.dataframe(
                weekly_data,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning("No weekly records available.")

        show_download_button(
            weekly_data,
            "weekly_delay_analysis.csv",
            "download_weekly"
        )

    else:
        st.warning("Weekly CSV column names do not match the expected fields.")

st.divider()


# --------------------------------------------------
# 5. FLIGHT DELAY SEVERITY ANALYSIS
# --------------------------------------------------

st.header("⚠️ Flight Delay Severity Analysis")

if not show_missing_message(severity_df, "Delay Severity Analysis"):

    category_col = find_column(
        severity_df,
        ["Delay_Category", "Delay_Severity", "Category"]
    )

    percentage_col = find_column(
        severity_df,
        ["Percentage", "Flight_Percentage", "Delay_Percentage"]
    )

    if category_col and percentage_col:

        severity_data = severity_df.copy()

        severity_data[percentage_col] = pd.to_numeric(
            severity_data[percentage_col], errors="coerce"
        )

        severity_data = severity_data.dropna(
            subset=[category_col, percentage_col]
        )

        st.subheader("Distribution of Flight Delay Categories")

        if not severity_data.empty:

            st.bar_chart(
                severity_data.set_index(category_col)[percentage_col]
            )

            st.dataframe(
                severity_data,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning("No delay severity records available.")

        show_download_button(
            severity_data,
            "delay_severity_analysis.csv",
            "download_severity"
        )

    else:
        st.warning(
            "Could not identify the delay category and percentage columns."
        )

st.divider()


# --------------------------------------------------
# 6. MACHINE LEARNING PREDICTION
# --------------------------------------------------

st.header("🤖 Flight Arrival Delay Prediction")

st.markdown(
    "Predict the expected arrival delay using the trained "
    "**Random Forest Regression Model**."
)

if model is not None:

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            airline = st.selectbox(
                "Select Airline",
                [
                    "AA", "AS", "B6", "DL", "EV", "F9",
                    "HA", "MQ", "NK", "OO", "UA", "US",
                    "VX", "WN"
                ]
            )

            month = st.selectbox(
                "Select Month",
                list(range(1, 13)),
                format_func=lambda x: [
                    "January", "February", "March", "April",
                    "May", "June", "July", "August",
                    "September", "October", "November", "December"
                ][x - 1]
            )

            day = st.number_input(
                "Day of Month",
                min_value=1,
                max_value=31,
                value=15
            )

        with col2:

            weekday = st.selectbox(
                "Day of Week",
                [
                    "Monday", "Tuesday", "Wednesday",
                    "Thursday", "Friday", "Saturday", "Sunday"
                ]
            )

            departure_delay = st.number_input(
                "Departure Delay (minutes)",
                min_value=-60,
                max_value=1000,
                value=20
            )

            distance = st.number_input(
                "Flight Distance (miles)",
                min_value=1,
                max_value=10000,
                value=500
            )

        predict_button = st.form_submit_button(
            "🔮 Predict Arrival Delay",
            use_container_width=True
        )

    if predict_button:

        weekday_number = {
            "Monday": 1,
            "Tuesday": 2,
            "Wednesday": 3,
            "Thursday": 4,
            "Friday": 5,
            "Saturday": 6,
            "Sunday": 7
        }

        input_data = pd.DataFrame([{
            "MONTH": month,
            "DAY": day,
            "DAY_OF_WEEK": weekday_number[weekday],
            "AIRLINE": airline,
            "DEPARTURE_DELAY": departure_delay,
            "DISTANCE": distance
        }])

        try:

            prediction = model.predict(input_data)[0]

            st.subheader("Prediction Result")

            st.metric(
                "Predicted Arrival Delay",
                f"{prediction:.2f} minutes"
            )

            if prediction > 0:
                st.warning(
                    f"The flight is expected to arrive approximately "
                    f"{prediction:.2f} minutes late."
                )

            elif prediction < 0:
                st.success(
                    f"The flight is expected to arrive approximately "
                    f"{abs(prediction):.2f} minutes early."
                )

            else:
                st.success("The flight is expected to arrive on time.")

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )

else:

    st.error(
        "ML model not found. Please check "
        "ml/flight_delay_model.pkl."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#aabbd0;">
        <p><b>Airport Ground Operations Intelligence</b></p>
        <p>Developed by Salmiya K A</p>
        <p>Python | Pandas | NumPy | Matplotlib | Scikit-learn | Streamlit</p>
        <p>2015 US Flight Dataset</p>
    </div>
    """,
    unsafe_allow_html=True
)
