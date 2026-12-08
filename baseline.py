
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

from evaluation import evaluate_model


def baseline(X_train, X_test, y_train, y_test):

    baseline_model = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("model", DummyClassifier(strategy="most_frequent"))
    ])

    baseline_model.fit(X_train, y_train)

    baseline_pred = baseline_model.predict(X_test)

    results = evaluate_model(
        "Baseline", y_test, baseline_pred
    )

    baseline_cv_scores = cross_val_score(
        baseline_model, X_train, y_train,
        cv=5, scoring="balanced_accuracy"
    )

    results["CV Score"] = baseline_cv_scores.mean()

    print("Baseline Accuracy:", results["Accuracy"])
    print("Baseline CV Score:", baseline_cv_scores.mean())

    return results
