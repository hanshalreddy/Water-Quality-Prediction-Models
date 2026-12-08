
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV

from evaluation import evaluate_model


def knn(X_train, X_test, y_train, y_test):

    knn_default = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ])

    knn_default.fit(X_train, y_train)
    knn_default_pred = knn_default.predict(X_test)

    default_results = evaluate_model(
        "Default KNN", y_test, knn_default_pred
    )

    knn_cv_scores = cross_val_score(
        knn_default, X_train, y_train,
        cv=5, scoring="balanced_accuracy"
    )

    print("KNN CV Score:", knn_cv_scores.mean())

    default_results["CV Score"] = knn_cv_scores.mean()

    parameters = {
        "model__n_neighbors": [3, 5, 11, 21],
        "model__weights": ["uniform", "distance"]
    }

    grid_search = GridSearchCV(
        knn_default, parameters,
        cv=5, scoring="balanced_accuracy"
    )

    grid_search.fit(X_train, y_train)

    print("Best KNN Parameters:", grid_search.best_params_)
    print("Best CV Score:", grid_search.best_score_)

    knn_tuned = grid_search.best_estimator_
    knn_tuned_pred = knn_tuned.predict(X_test)

    tuned_results = evaluate_model(
        "Tuned KNN", y_test, knn_tuned_pred
    )

    tuned_results["CV Score"] = grid_search.best_score_

    return default_results, tuned_results, knn_tuned_pred
