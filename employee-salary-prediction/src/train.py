
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# 1. Find project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 2. Load dataset
data_path = PROJECT_DIR / "data" / "raw" / "salary_data.csv"
df = pd.read_csv(data_path)

# 3. Separate features and target
X = df[["experience"]]
y = df["salary"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make predictions
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

# 7. Evaluate model
train_mae = mean_absolute_error(y_train, train_predictions)
test_mae = mean_absolute_error(y_test, test_predictions)

train_r2 = r2_score(y_train, train_predictions)
test_r2 = r2_score(y_test, test_predictions)

print("Model Training Completed!")
print("Train MAE:", train_mae)
print("Test MAE:", test_mae)
print("Train R2:", train_r2)
print("Test R2:", test_r2)

# 8. Save trained model
model_path = PROJECT_DIR / "models" / "linear_regression.joblib"

joblib.dump(model, model_path)

print("Model saved successfully!")
