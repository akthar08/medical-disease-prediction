import os
import sys
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.preprocess import clean_diabetes_data

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "datasets", "diabetes.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "diabetes_model.pkl")


def main():
    df = pd.read_csv(DATA_PATH)
    print("Diabetes columns:", df.columns.tolist())

    df = clean_diabetes_data(df)

    target_column = "Outcome"
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in diabetes dataset.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Diabetes Model Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, y_pred))

    model_package = {
        "model": model,
        "feature_names": list(X.columns),
        "target_name": target_column,
        "disease_name": "Diabetes"
    }

    joblib.dump(model_package, MODEL_PATH)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    main()