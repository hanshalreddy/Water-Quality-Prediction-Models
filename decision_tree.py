from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV

from evaluation import evaluate_model


def decision_tree(X_train, X_test, y_train, y_test):

    dt_default = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("model", DecisionTreeClassifier(random_state=42))
    ])

    dt_default.fit(X_train, y_train)

    dt_default_pred = dt_default.predict(X_test)

    default_results = evaluate_model(
        "Default Decision Tree", y_test, dt_default_pred
    )

    dt_cv_scores = cross_val_score(
        dt_default, X_train, y_train,
        cv=5, scoring="balanced_accuracy"
    )

    print("Decision Tree CV Score:", dt_cv_scores.mean())

    default_results["CV Score"] = dt_cv_scores.mean()

    parameters = {
        "model__max_depth": [4, 8, None],
        "model__min_samples_leaf": [1, 5],
        "model__class_weight": [None, "balanced"]
    }

    grid_search = GridSearchCV(
        dt_default, parameters,
        cv=5, scoring="balanced_accuracy"
    )

    grid_search.fit(X_train, y_train)

    print("Best Decision Tree Parameters:")
    print(grid_search.best_params_)
    print("Best CV Score:", grid_search.best_score_)

    dt_tuned = grid_search.best_estimator_

    dt_tuned_pred = dt_tuned.predict(X_test)

    tuned_results = evaluate_model(
        "Tuned Decision Tree", y_test, dt_tuned_pred
    )

    tuned_results["CV Score"] = grid_search.best_score_

    return default_results, tuned_results, dt_tuned_pred
