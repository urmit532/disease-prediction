"""
generate_data.py
================
Generates realistic synthetic datasets for:
  1. Diabetes Prediction  (based on PIMA Indians Diabetes Dataset features)
  2. Heart Disease Prediction (based on Cleveland Heart Disease Dataset features)

Distributions are tuned to mimic real-world clinical data statistics.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 3000  # number of samples per dataset


def generate_diabetes_data(n: int = N) -> pd.DataFrame:
    """Generate a synthetic diabetes dataset.

    Features
    --------
    Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
    BMI, DiabetesPedigreeFunction, Age → Outcome (0/1)
    """
    data = {}
    data["Pregnancies"] = np.random.randint(0, 18, n)
    data["Glucose"] = np.random.normal(120, 32, n).clip(70, 200).astype(int)
    data["BloodPressure"] = np.random.normal(72, 12, n).clip(40, 122).astype(int)
    data["SkinThickness"] = np.random.normal(29, 10, n).clip(0, 99).astype(int)
    data["Insulin"] = np.random.normal(80, 115, n).clip(0, 846).astype(int)
    data["BMI"] = np.round(np.random.normal(32, 7, n).clip(18.0, 67.0), 1)
    data["DiabetesPedigreeFunction"] = np.round(
        np.random.exponential(0.47, n).clip(0.078, 2.42), 3
    )
    data["Age"] = np.random.randint(21, 82, n)

    df = pd.DataFrame(data)

    # Realistic outcome via logistic model
    log_odds = (
        -8.0
        + 0.030 * df["Glucose"]
        + 0.070 * df["BMI"]
        + 0.040 * df["Age"]
        + 0.150 * df["Pregnancies"]
        + 0.800 * df["DiabetesPedigreeFunction"]
    )
    prob = 1 / (1 + np.exp(-log_odds))
    df["Outcome"] = (np.random.rand(n) < prob).astype(int)
    return df


def generate_heart_disease_data(n: int = N) -> pd.DataFrame:
    """Generate a synthetic heart disease dataset.

    Features
    --------
    Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS,
    RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope → HeartDisease (0/1)
    """
    data = {}
    data["Age"] = np.random.randint(28, 78, n)
    data["Sex"] = np.random.randint(0, 2, n)
    data["ChestPainType"] = np.random.choice(
        [0, 1, 2, 3], n, p=[0.14, 0.22, 0.30, 0.34]
    )
    data["RestingBP"] = np.random.normal(132, 18, n).clip(80, 200).astype(int)
    data["Cholesterol"] = np.random.normal(244, 52, n).clip(100, 603).astype(int)
    data["FastingBS"] = np.random.choice([0, 1], n, p=[0.77, 0.23])
    data["RestingECG"] = np.random.choice([0, 1, 2], n, p=[0.60, 0.20, 0.20])
    data["MaxHR"] = np.random.normal(137, 26, n).clip(60, 202).astype(int)
    data["ExerciseAngina"] = np.random.choice([0, 1], n, p=[0.59, 0.41])
    data["Oldpeak"] = np.round(
        np.random.normal(0.89, 1.07, n).clip(-2.6, 6.2), 1
    )
    data["ST_Slope"] = np.random.choice([0, 1, 2], n, p=[0.06, 0.43, 0.51])

    df = pd.DataFrame(data)

    log_odds = (
        -3.0
        + 0.040 * df["Age"]
        + 0.600 * df["Sex"]
        - 0.400 * df["ChestPainType"]
        - 0.010 * df["MaxHR"]
        + 0.500 * df["ExerciseAngina"]
        + 0.400 * df["Oldpeak"]
        - 0.500 * df["ST_Slope"]
    )
    prob = 1 / (1 + np.exp(-log_odds))
    df["HeartDisease"] = (np.random.rand(n) < prob).astype(int)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    df_d = generate_diabetes_data()
    df_d.to_csv("data/diabetes.csv", index=False)
    print(f"✅ Diabetes dataset: {df_d.shape} | Positive rate: {df_d['Outcome'].mean():.2%}")

    df_h = generate_heart_disease_data()
    df_h.to_csv("data/heart_disease.csv", index=False)
    print(f"✅ Heart Disease dataset: {df_h.shape} | Positive rate: {df_h['HeartDisease'].mean():.2%}")

    print("\nDatasets saved to data/")
