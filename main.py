
import os
import pandas as pd

from preprocessing import load_data, split_data
from eda import explore_data

from baseline import baseline
from logistic_regression import logistic_regression
from knn import knn
from decision_tree import decision_tree
from random_forest import random_forest

from evaluation import compare_models, plot_confusion_matrices


def run_project(filename, target, folder):

    os.makedirs(folder, exist_ok=True)

    df = load_data(filename, target)

    explore_data(df, target, folder)

    X_train, X_test, y_train, y_test = split_data(df, target)

    baseline_results = baseline(
        X_train, X_test, y_train, y_test
    )

    lr_default, lr_tuned, lr_pred = logistic_regression(
        X_train, X_test, y_train, y_test, folder
    )

    knn_default, knn_tuned, knn_pred = knn(
        X_train, X_test, y_train, y_test
    )

    dt_default, dt_tuned, dt_pred = decision_tree(
        X_train, X_test, y_train, y_test
    )

    rf_default, rf_tuned, rf_engineered, rf_pred = random_forest(
        X_train, X_test, y_train, y_test, folder
    )

    results = [
        baseline_results,
        lr_default,
        lr_tuned,
        knn_default,
        knn_tuned,
        dt_default,
        dt_tuned,
        rf_default,
        rf_tuned,
        rf_engineered
    ]

    final_results = compare_models(results, folder)

    predictions = {
        "Logistic Regression": lr_pred,
        "KNN": knn_pred,
        "Decision Tree": dt_pred,
        "Random Forest": rf_pred
    }

    plot_confusion_matrices(y_test, predictions, folder)

    return final_results


if __name__ == "__main__":

    print("\nDATASET 1: WATER POTABILITY")

    dataset1_results = run_project(
        "data/water_potability.csv",
        "Potability",
        "results/dataset1"
    )

    print("\nDATASET 2: WATER QUALITY")

    dataset2_results = run_project(
        "data/waterQuality1.csv",
        "is_safe",
        "results/dataset2"
    )

    dataset1_results["Dataset"] = "Water Potability"
    dataset2_results["Dataset"] = "Water Quality"

    combined_results = pd.concat(
        [dataset1_results, dataset2_results],
        ignore_index=True
    )

    combined_results.to_csv(
        "results/combined_results.csv",
        index=False
    )

    print("\nCombined Model Results:")
    print(combined_results.round(4).to_string(index=False))

    print("\nProject completed successfully.")
