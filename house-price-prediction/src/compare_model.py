
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("./data/raw/california_housing.csv")

# 2. Separate features and target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 3. Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Load saved models
models = {
    "Linear Regression": joblib.load("./models/linear_regression.joblib"),
    "Decision Tree": joblib.load("./models/decision_tree.joblib"),
    "Random Forest": joblib.load("./models/random_forest.joblib")
}

# 5. Evaluate each model
results = []

for model_name, model in models.items():
    y_pred = model.predict(x_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

# 6. Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# 7. Identify best model by R2
best_model = results_df.loc[results_df["R2 Score"].idxmax()]

print("\nBest Model:", best_model["Model"])
print("Best R2 Score:", best_model["R2 Score"])
