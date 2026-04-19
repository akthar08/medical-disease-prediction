import pandas as pd


def clean_diabetes_data(df):
    df = df.copy()
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        if col in df.columns:
            df[col] = df[col].replace(0, df[col].median())
    return df


def clean_heart_data(df):
    df = df.copy()

    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def clean_liver_data(df):
    df = df.copy()

    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0}).fillna(df["Gender"])

    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        df[col] = df[col].fillna(df[col].median())

    return df


def prepare_uploaded_input(df, expected_columns):
    df = df.copy()

    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0

    return df[expected_columns]