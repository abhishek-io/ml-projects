# House Price Prediction

## 1. Overview

This project uses Machine Learning to predict median house values based on geographical and housing-related features from the California Housing dataset.

The goal is to understand the complete Machine Learning workflow, from data exploration and model training to evaluation and prediction.

## 2. Dataset

- **Dataset:** California Housing Dataset
- **Source:** Scikit-learn
- **Total records:** 20,640
- **Input features:** 8
- **Target variable:** `MedHouseVal`

### Input Features

- `MedInc` – Median income
- `HouseAge` – Median house age
- `AveRooms` – Average number of rooms
- `AveBedrms` – Average number of bedrooms
- `Population` – Population of the area
- `AveOccup` – Average household occupancy
- `Latitude` – Geographical latitude
- `Longitude` – Geographical longitude

**Note:** Each record represents a geographical area (census block group), not an individual house. The target value is measured in units of $100,000.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 4. Project Structure

```text
house-price-prediction/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── linear_regression.joblib
├── notebooks/
│   └── house_price_prediction.ipynb
├── src/
│   ├── download_dataset.py
│   ├── train.py
│   └── predict.py
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## 5. Exploratory Data Analysis (EDA)

The following analysis was performed:

- Inspected the dataset using `head()`, `info()` and `describe()`.
- Checked for missing values and duplicate records.
- Visualized target variable distribution using histograms.
- Used boxplots to inspect distributions and potential outliers.
- Created a correlation heatmap to understand relationships between features.

### Data Quality

- Missing values: 0
- Duplicate records: 0

## 6. Data Preprocessing

- Separated input features (`X`) and target (`y`).
- Split the dataset into training and testing sets.
- Used 80% of the data for training and 20% for testing.
- Used `random_state=42` for reproducibility.

## 7. Model Used

### Linear Regression

Linear Regression was trained to predict median house values using the eight input features.

The trained model was saved using Joblib so it can be reused without training again.

## 8. Model Evaluation

The model was evaluated using Mean Absolute Error (MAE) and R² Score.

| Metric | Training | Testing |
|---|---:|---:|
| MAE | 0.5286 | 0.5332 |
| R² Score | 0.6126 | 0.5758 |

The test MAE of 0.5332 represents an average absolute error of approximately $53,320.

The test R² score of 0.5758 indicates that the model explains approximately 57.6% of the variation in the target values.

## 9. How to Run the Project

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd house-price-prediction
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download the dataset

```bash
python src/download_dataset.py
```

### Step 6: Train the model

```bash
python src/train.py
```

### Step 7: Make predictions

```bash
python src/predict.py
```

Follow the prompts and enter the eight feature values to get a prediction.

## 10. Results

The Linear Regression model successfully learned relationships between housing-related features and median house values.

The model can make predictions on unseen data, although its performance leaves room for improvement.

## 11. Limitations

- The model predicts median values for geographical areas, not individual houses.
- The dataset has a target-value ceiling of 5.0 (equivalent to $500,000), so some higher values are capped.
- Linear Regression may not capture complex, nonlinear relationships in housing data.
- Predictions are based on historical dataset information and should not be treated as current market valuations.

## 12. Future Improvements

- Experiment with Random Forest Regression.
- Compare multiple regression algorithms.
- Improve model performance through hyperparameter tuning.
- Build a prediction interface using Streamlit.
- Deploy the application.

## 13. Author

GitHub: [abhishek-io](https://github.com/abhishek-io)

