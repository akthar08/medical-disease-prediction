import os
import sys
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Import preprocess
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.preprocess import clean_heart_data


# Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "datasets", "heart.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "heart_model.pkl")


def main():
    # Load dataset
    df = pd.read_csv(DATA_PATH)
    print("Heart columns:", df.columns.tolist())

    # Clean dataset
    df = clean_heart_data(df)

    # Target column
    target_column = "HeartDisease"
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")

    # Split input and output
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # 🔥 IMPORTANT: Convert categorical columns to numeric
    X = pd.get_dummies(X, drop_first=True)

    print("Final feature columns after encoding:")
    print(X.columns.tolist())

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nHeart Model Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save model
    model_package = {
        "model": model,
        "feature_names": list(X.columns),
        "target_name": target_column,
        "disease_name": "Heart Disease"
    }

    joblib.dump(model_package, MODEL_PATH)
    print("\nModel saved successfully at:", MODEL_PATH)


if __name__ == "__main__":
    main()