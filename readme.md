# ✈️ Airport Ground Operations Intelligence

### Flight Delay Analysis | Taxi-Time Efficiency | Operational Bottleneck Detection | Machine Learning

## Project Overview

Airport Ground Operations Intelligence is an end-to-end Data Science project that analyzes real-world US flight data to understand airline performance, airport taxi-time efficiency, and flight delay patterns.

The project combines Exploratory Data Analysis (EDA), data visualization, and Machine Learning to generate operational insights and predict flight arrival delays.

An interactive Streamlit dashboard allows users to explore flight operations and make arrival delay predictions using a trained Random Forest Regression model.

## Project Objectives

- Analyze airport taxi-out and taxi-in times.
- Identify airports with higher average taxi-out times.
- Compare flight delay performance across airlines.
- Examine monthly and weekly flight delay patterns.
- Classify flight delays based on severity.
- Build a Machine Learning model to predict arrival delays.
- Develop an interactive dashboard for exploring operational insights.

## Dataset

**Source:** US Flight Delays Dataset from Kaggle.

The original dataset contains approximately 5.8 million flight records from 2015.

Dataset files:
- `flights.csv`
- `airlines.csv`
- `airports.csv`
- `L_AIRPORT_ID.csv`

Cancelled and diverted flights were excluded from the operational analysis.

**Note:** The original dataset is not included in this GitHub repository because of its large size. Download the dataset and place the required CSV files inside the `dataset/` folder.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Data Cleaning and Preprocessing

- Inspected dataset structure and data types.
- Identified missing values.
- Removed cancelled and diverted flights from operational analysis.
- Selected relevant operational columns.
- Standardized airport identifiers.
- Prepared data for analysis and Machine Learning.

## Exploratory Data Analysis

### 1. Airport Taxi-Time Analysis
Analyzed average taxi-out and taxi-in times to identify airports with longer ground movement times.

### 2. Airline Delay Analysis
Compared airlines based on:
- Total flights
- Average departure delay
- Average arrival delay
- Percentage of departures delayed by more than 15 minutes

### 3. Monthly Flight Delay Analysis
Examined average arrival delays across all 12 months.

### 4. Weekly Flight Delay Analysis
Compared average arrival delays across the seven days of the week.

### 5. Flight Delay Severity Analysis
Classified departure delays into four categories:
- On Time / Early
- Minor Delay (1–15 minutes)
- Moderate Delay (16–60 minutes)
- Severe Delay (more than 60 minutes)

## Machine Learning: Flight Arrival Delay Prediction

A Random Forest Regression model was developed to predict flight arrival delays.

**Input Features:**
- Month
- Day
- Day of Week
- Airline
- Departure Delay
- Flight Distance

**Target Variable:**
- Arrival Delay (minutes)

The model uses a preprocessing pipeline with One-Hot Encoding for airline information and trains a Random Forest Regressor.

### Model Performance

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 8.97 minutes |
| Root Mean Squared Error (RMSE) | 12.82 minutes |
| R² Score | 0.8944 |

The model achieved an R² score of 0.8944 on the test split, indicating that it explained approximately 89.44% of the variation in the test data.

## Interactive Streamlit Dashboard

The project includes an interactive dashboard with:

- Airline, month, and airport filters.
- Flight operation overview and KPI metrics.
- Airline performance visualization.
- Airport taxi-time comparison.
- Monthly and weekly delay analysis.
- Flight delay severity distribution.
- Data tables and CSV downloads.
- Machine Learning-based arrival delay prediction.

Users can select flight details and obtain an estimated arrival delay.

## Key Findings

- Spirit Air Lines recorded the highest average arrival delay at approximately 14.47 minutes.
- Frontier Airlines recorded the second-highest average arrival delay at approximately 12.50 minutes.
- Alaska Airlines recorded an average arrival delay of approximately -0.98 minutes.
- June recorded the highest average arrival delay at approximately 9.60 minutes.
- Monday recorded the highest average arrival delay at approximately 6.00 minutes.
- Approximately 62.98% of operational flights departed on time or early.
- Approximately 5.61% of operational flights experienced severe departure delays exceeding 60 minutes.

## Project Structure

```text
Airport_Ground_Operations_Intelligence/
│
├── dataset/
│
├── notebooks/
│   └── airport_analysis.ipynb
│
├── outputs/
│   ├── airline_delay_analysis.csv
│   ├── airport_taxi_analysis.csv
│   ├── monthly_delay_analysis.csv
│   ├── weekly_delay_analysis.csv
│   ├── delay_severity_analysis.csv
│   └── Visualization PNG files
│
├── ml/
│   ├── train_model.py
│   ├── predict.py
│   └── flight_delay_model.pkl
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/salmiyaka/Airport-Ground-Operations-Intelligence.git
```

### 2. Navigate to the Project Folder

```bash
cd Airport-Ground-Operations-Intelligence
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Download the US Flight Delays dataset from Kaggle and place the required CSV files inside the `dataset/` folder.

### 5. Run the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

### 6. Train the Machine Learning Model (Optional)

```bash
python ml/train_model.py
```

## Conclusion

This project demonstrates how large-scale flight data can be used to understand airline performance, airport ground operations, and flight delay patterns.

By combining data analysis, visualization, and Machine Learning, the project provides an interactive platform for exploring operational insights and predicting flight arrival delays.

## Author

**Salmiya K A**