
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_data(filename, target):
    df = pd.read_csv(filename)

    print("Original dataset shape:", df.shape)

    df = df.apply(pd.to_numeric, errors="coerce")

    df = df[df[target].isin([0, 1])]

    print("Missing values:")
    print(df.isnull().sum())

    print("Duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()

    print("Cleaned dataset shape:", df.shape)
    print(df.describe())

    return df


def split_data(df, target):
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


def engineer_features(X):
    X = X.copy()

    if "ph" in X.columns:
        X["pH_deviation"] = abs(X["ph"] - 7)

    else:
        for column in ["ammonia", "arsenic", "cadmium"]:
            X[column + "_log"] = np.log1p(
                X[column].where(X[column] >= 0)
            )

    return X
