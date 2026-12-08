import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)


def evaluate_model(name, y_test, predictions):

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    balanced_accuracy = balanced_accuracy_score(y_test, predictions)

    print("\n" + name + " Results")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Balanced Accuracy": balanced_accuracy
    }


def plot_confusion_matrices(y_test, predictions, folder):

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for ax, (name, pred) in zip(axes.flatten(), predictions.items()):

        cm = confusion_matrix(y_test, pred, labels=[0, 1])

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Non-Potable", "Potable"],
            yticklabels=["Non-Potable", "Potable"]
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(folder + "/confusion_matrices.png")
    plt.close()


def compare_models(results, folder):

    results_df = pd.DataFrame(results)

    print("\nFinal Model Comparison")
    print(results_df.round(4).to_string(index=False))

    results_df.to_csv(
        folder + "/model_results.csv", index=False
    )

    results_df.set_index("Model")[
        ["Accuracy", "Balanced Accuracy", "F1-Score"]
    ].plot(kind="bar", figsize=(12, 6))

    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(folder + "/model_comparison.png")
    plt.close()

    return results_df