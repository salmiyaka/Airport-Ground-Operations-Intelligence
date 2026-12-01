
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "flights.csv"
MODEL_PATH = BASE_DIR / "ml" / "flight_delay_model.pkl"


print("Loading flight dataset...")

# Read only the required columns in smaller chunks
required_columns = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "AIRLINE",
    "DEPARTURE_DELAY",
    "DISTANCE",
    "ARRIVAL_DELAY",
    "CANCELLED",
    "DIVERTED"
]

sampled_chunks = []

for chunk in pd.read_csv(
    DATA_PATH,
    usecols=required_columns,
    chunksize=250000
):
    # Remove cancelled and diverted flights
    chunk = chunk[
        (chunk["CANCELLED"] == 0) &
        (chunk["DIVERTED"] == 0)
    ]

    # Remove rows with missing required values
    chunk = chunk.dropna(subset=required_columns)

    # Take a sample from each chunk
    if not chunk.empty:
        sampled_chunks.append(
            chunk.sample(
                n=min(10000, len(chunk)),
                random_state=42
            )
        )

# Combine samples
data = pd.concat(sampled_chunks, ignore_index=True)

# Keep a maximum of 100,000 records
if len(data) > 100000:
    data = data.sample(n=100000, random_state=42)

print("Dataset prepared!")
print("Sample records:", len(data))


# Input features and target
features = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "AIRLINE",
    "DEPARTURE_DELAY",
    "DISTANCE"
]

X = data[features]
y = data["ARRIVAL_DELAY"]


# Categorical and numerical columns
categorical_features = ["AIRLINE"]

numerical_features = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEPARTURE_DELAY",
    "DISTANCE"
]


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "airline",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numbers",
            "passthrough",
            numerical_features
        )
    ]
)


# Random Forest model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("Training Random Forest model...")

model.fit(X_train, y_train)


# Predictions
predictions = model.predict(X_test)


# Model evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)


print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Mean Absolute Error:", round(mae, 2), "minutes")
print("Root Mean Squared Error:", round(rmse, 2), "minutes")
print("R2 Score:", round(r2, 4))


# Save trained model
joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved at:", MODEL_PATH)