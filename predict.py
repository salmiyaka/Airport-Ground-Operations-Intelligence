
import joblib
import pandas as pd
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ml" / "flight_delay_model.pkl"

model = joblib.load(MODEL_PATH)

print("\n✈️ AIRPORT FLIGHT DELAY PREDICTION")
print("----------------------------------")

# Get flight details
month = int(input("Enter month (1-12): "))
day = int(input("Enter day (1-31): "))
day_of_week = int(input("Enter day of week (1=Monday, 7=Sunday): "))

airline = input("Enter airline code (example: AA, DL, UA): ").strip().upper()

departure_delay = float(
    input("Enter departure delay in minutes: ")
)

distance = float(
    input("Enter flight distance in miles: ")
)

# Prepare input
flight_data = pd.DataFrame([{
    "MONTH": month,
    "DAY": day,
    "DAY_OF_WEEK": day_of_week,
    "AIRLINE": airline,
    "DEPARTURE_DELAY": departure_delay,
    "DISTANCE": distance
}])

# Predict arrival delay
prediction = model.predict(flight_data)[0]

print("\n----------------------------------")
print("FLIGHT PREDICTION RESULT")
print("----------------------------------")

print(f"Airline: {airline}")
print(f"Departure Delay: {departure_delay} minutes")
print(f"Predicted Arrival Delay: {prediction:.2f} minutes")

if prediction <= 0:
    print("Status: Expected to arrive on time or early.")
else:
    print("Status: Expected to arrive late.")

print("----------------------------------")
