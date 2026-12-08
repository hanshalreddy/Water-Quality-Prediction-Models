import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.base import clone

from preprocessing import engineer_features
from evaluation import evaluate_model


def random_forest(X_train, X_test, y_train, y_test, folder):

    rf_default = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("model", RandomForestClassifier(random_state=42))
    ])

    rf_default.fit(X_train, y_train)

    rf_default_pred = rf_default.predict(X_test)

    default_results = evaluate_model(
        "Default Random Forest", y_test, rf_default_pred
    )

    rf_cv_scores = cross_val_score(
        rf_default, X_train, y_train,
        cv=5, scoring="balanced_accuracy"
    )

    print("Random Forest CV Score:", rf_cv_scores.mean())

    default_results["CV Score"] = rf_cv_scores.mean()

    parameters = {
        "model__n_estimators": [50, 100],
        "model__max_depth": [8, None],
        "model__class_weight": [None, "balanced"]
    }

    grid_search = GridSearchCV(
        rf_default, parameters,
        cv=5, scoring="balanced_accuracy"
    )

    grid_search.fit(X_train, y_train)

    print("Best Random Forest Parameters:")
    print(grid_search.best_params_)
    print("Best CV Score:", grid_search.best_score_)

    rf_tuned = grid_search.best_estimator_

    rf_tuned_pred = rf_tuned.predict(X_test)

    tuned_results = evaluate_model(
        "Tuned Random Forest", y_test, rf_tuned_pred
    )

    tuned_results["CV Score"] = grid_search.best_score_

    # Feature importance
    feature_importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": rf_tuned.named_steps["model"].feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance", ascending=True
    )

    print("Random Forest Feature Importance:")
    print(feature_importance)

    plt.figure(figsize=(10, 6))

    plt.barh(
        feature_importance["Feature"],
        feature_importance["Importance"],
        color="skyblue"
    )

    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Water Quality Feature")
    plt.tight_layout()
    plt.savefig(folder + "/random_forest_importance.png")
    plt.close()

    X_train_new = engineer_features(X_train)
    X_test_new = engineer_features(X_test)

    rf_engineered = clone(rf_tuned)

    engineered_cv_scores = cross_val_score(
        rf_engineered, X_train_new, y_train,
        cv=5, scoring="balanced_accuracy"
    )

    rf_engineered.fit(X_train_new, y_train)

    rf_engineered_pred = rf_engineered.predict(X_test_new)

    engineered_results = evaluate_model(
        "Random Forest with Engineered Features",
        y_test, rf_engineered_pred
    )

    engineered_results["CV Score"] = engineered_cv_scores.mean()

    return (
        default_results,
        tuned_results,
        engineered_results,
        rf_tuned_pred
    )
