import pandas as pd
from sklearn.datasets import fetch_california_housing
from pathlib import Path

# Download dataset
# as_frame=True tells it to return the data in Pandas-friendly format.
housing = fetch_california_housing(as_frame=True)

# Convert into DataFrame
df = housing.frame

# Find project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Save dataset
data_path = PROJECT_DIR / 'data' / 'raw' / 'california_housing.csv'

df.to_csv(data_path, index=False)

print('Data downloded successfully')
print('Dataset shape: ', df.shape)
print(df.head())
