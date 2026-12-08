
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV

from evaluation import evaluate_model


def logistic_regression(X_train, X_test, y_train, y_test, folder):

    lr_default = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            solver="liblinear",
            random_state=42
        ))
    ])

    lr_default.fit(X_train, y_train)
    lr_default_pred = lr_default.predict(X_test)

    default_results = evaluate_model(
        "Default Logistic Regression", y_test, lr_default_pred
    )

    # Cross-validation
    lr_cv_scores = cross_val_score(
        lr_default, X_train, y_train,
        cv=5, scoring="balanced_accuracy"
    )

    print("Logistic Regression CV Score:", lr_cv_scores.mean())

    default_results["CV Score"] = lr_cv_scores.mean()

    parameters = {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"]
    }

    grid_search = GridSearchCV(
        lr_default, parameters,
        cv=5, scoring="balanced_accuracy"
    )

    grid_search.fit(X_train, y_train)

    print("Best Logistic Regression Parameters:")
    print(grid_search.best_params_)
    print("Best CV Score:", grid_search.best_score_)

    lr_tuned = grid_search.best_estimator_
    lr_tuned_pred = lr_tuned.predict(X_test)

    tuned_results = evaluate_model(
        "Tuned Logistic Regression", y_test, lr_tuned_pred
    )

    tuned_results["CV Score"] = grid_search.best_score_

    coefficients = pd.DataFrame({
        "Feature": X_train.columns,
        "Coefficient": lr_default.named_steps["model"].coef_[0]
    })

    coefficients = coefficients.sort_values("Coefficient")

    print(coefficients)

    plt.figure(figsize=(9, 6))

    plt.barh(
        coefficients["Feature"],
        coefficients["Coefficient"],
        color="skyblue"
    )

    plt.axvline(0, color="black")
    plt.title("Default Logistic Regression Coefficients")
    plt.xlabel("Coefficient")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(folder + "/logistic_coefficients.png")
    plt.close()

    return default_results, tuned_results, lr_tuned_pred
