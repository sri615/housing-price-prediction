# Housing Price Prediction using Feature Engineering and Random Forest

## Project Overview

This project focuses on predicting house prices using the Boston Housing Dataset. The dataset contains various housing-related features such as crime rate, number of rooms, pollution levels, tax rates, and other socioeconomic factors.

The objective is to apply data preprocessing and feature engineering techniques to improve the quality of the dataset and build a machine learning model capable of predicting house prices accurately.

---

## Dataset Information

The dataset contains **506 records** and **14 attributes**.

### Features

| Feature | Description                                    |
| ------- | ---------------------------------------------- |
| crim    | Crime rate per capita                          |
| zn      | Residential land zoned for large lots          |
| indus   | Proportion of industrial area                  |
| chas    | Charles River dummy variable (0 = No, 1 = Yes) |
| nox     | Nitric oxide concentration                     |
| rm      | Average number of rooms per dwelling           |
| age     | Percentage of older houses                     |
| dis     | Distance to employment centers                 |
| rad     | Accessibility to highways                      |
| tax     | Property tax rate                              |
| ptratio | Student-teacher ratio                          |
| b       | Demographic statistic                          |
| lstat   | Percentage of lower-status population          |
| medv    | Median house value (Target Variable)           |

### Target Variable

**medv** – Median value of owner-occupied homes.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn

---

## Data Preprocessing

### 1. Missing Value Handling

Missing numerical values are replaced using the median value of each column.

```python
df[col] = df[col].fillna(df[col].median())
```

### 2. Feature Engineering

New interaction features are created to capture relationships between existing variables.

#### Features Created

| New Feature     | Formula        |
| --------------- | -------------- |
| rm_rad          | rm × rad       |
| rm_tax          | rm × tax       |
| crime_age       | crim × age     |
| pollution       | nox × indus    |
| rooms_tax_ratio | rm / (tax + 1) |

### 3. Log Transformation

Log transformation is applied to skewed features to improve data distribution.

Columns transformed:

* crim
* zn
* dis
* lstat

```python
df[col] = np.log1p(df[col])
```

---

## Enhanced Dataset

The processed dataset is saved as:

```text
EnhancedDataset.csv
```

This dataset contains:

* Original features
* Engineered features
* Log-transformed features
* Cleaned data

---

## Machine Learning Model

### Algorithm Used

Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor()
model.fit(X_train, y_train)
```

### Train-Test Split

* Training Data: 80%
* Testing Data: 20%

```python
train_test_split(X, y, test_size=0.2, random_state=42)
```

---

## Model Evaluation

The model is evaluated using:

### Mean Squared Error (MSE)

Measures the average prediction error.

```python
mean_squared_error(y_test, y_pred)
```

### Root Mean Squared Error (RMSE)

Provides error in the same unit as the target variable.

### R² Score

Measures how well the model explains the variance in house prices.

```python
r2_score(y_test, y_pred)
```

---

## Project Workflow

```text
Load Dataset
      ↓
Handle Missing Values
      ↓
Feature Engineering
      ↓
Log Transformation
      ↓
Create Enhanced Dataset
      ↓
Train-Test Split
      ↓
Train Random Forest Model
      ↓
Predict House Prices
      ↓
Evaluate Model
```

---

## Results

The project demonstrates how feature engineering and preprocessing can improve machine learning performance for house price prediction.

Key techniques used:

* Interaction Feature Creation
* Data Cleaning
* Log Transformation
* Random Forest Regression

---

## Deliverables

* EnhancedDataset.csv
* Preprocessing Code
* Trained Random Forest Model
* Project Documentation

---

## Conclusion

This project successfully applies feature engineering and preprocessing techniques to the Boston Housing Dataset. The enhanced dataset is then used to train a Random Forest Regressor for predicting house prices. Feature engineering helps capture hidden relationships between variables, resulting in better predictive performance.
