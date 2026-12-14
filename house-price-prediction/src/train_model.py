import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

import joblib

from pathlib import Path

# 0. Find project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv('./data/raw/california_housing.csv')


# 1. Seperate feature (x) and target (y)
X = df.drop("MedHouseVal", axis=1)
y = df['MedHouseVal']

# 2. Split data 80% training 20% testing
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Creating DecisionTreeRegressor model
# 1 is decision tree 2 is random forest
model_1 = DecisionTreeRegressor(max_depth=10, random_state=42)
model_2 = RandomForestRegressor(max_depth=10, random_state=42)


# 4. Train the model
model_1.fit(x_train, y_train)
model_2.fit(x_train, y_train)

# 5. Make prediciton
y_pred_1 = model_1.predict(x_test)
y_pred_2 = model_2.predict(x_test)


# 6. Evaluate the model
mse_1 = mean_squared_error(y_test, y_pred_1)
mse_2 = mean_squared_error(y_test,y_pred_2)

r2_1 = r2_score(y_test, y_pred_1)
r2_2 = r2_score(y_test,y_pred_2)

print('Decision tree')
print(f'MSE: {mse_1}')
print(f'r2: {r2_1}')
print()
print('Random forest')
print(f'MSE: {mse_2}')
print(f'r2: {r2_2}')
print()

# 7. Save trained model
model_path_1 = PROJECT_DIR / "models" / "decision_tree.joblib"
model_path_2 = PROJECT_DIR / "models" / "random_forest.joblib"

joblib.dump(model_1, model_path_1)
joblib.dump(model_2, model_path_2)

print("Model saved successfully!")