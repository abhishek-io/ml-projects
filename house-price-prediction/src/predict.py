import joblib
import pandas as pd
from pathlib import Path

# 0. Find project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 1. Load saved model
model_path = PROJECT_DIR / "models" / "linear_regression.joblib"
model = joblib.load(model_path)

# 2.Get user input for features
def get_user_input():
    print("please enter the following features")
    print()
    # Get user input for each feature
    MedInc = float(input("median income in block group: "))
    HouseAge = float(input("median house age in block group: "))
    AveRooms = float(input("average number of rooms per household: "))
    AveBedrms = float(input("average number of bedrooms per household: "))
    Population = float(input("population in block group: "))
    AveOccup = float(input("average number of occupants per household: "))
    Latitude = float(input("latitude of the block group: "))
    Longitude = float(input("longitude of the block group: "))
    
    return pd.DataFrame({
        "MedInc": [MedInc],
        "HouseAge": [HouseAge],
        "AveRooms": [AveRooms],
        "AveBedrms": [AveBedrms],
        "Population": [Population],
        "AveOccup": [AveOccup],
        "Latitude": [Latitude],
        "Longitude": [Longitude]
    })


prediction = model.predict(get_user_input())
print(f'Predicted median house value: ${prediction[0]:.2f} lakh')