
import joblib
import pandas as pd
from pathlib import Path

# Find project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load saved model
model_path = PROJECT_DIR / "models" / "linear_regression.joblib"
model = joblib.load(model_path)

# Get employee experience
experience = float(input("Enter years of experience: "))

# Make prediction
new_employee = pd.DataFrame({
    "experience": [experience]
})

prediction = model.predict(new_employee)

print("Predicted salary:", round(prediction[0], 2))
