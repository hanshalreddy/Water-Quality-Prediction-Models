
import matplotlib.pyplot as plt
import seaborn as sns


def explore_data(df, target, folder):

    print(df[target].value_counts())

    plt.figure(figsize=(6, 4))

    df[target].value_counts().sort_index().plot(
        kind="bar", color=["salmon", "skyblue"]
    )

    plt.title("Water Potability Distribution")
    plt.xlabel("Potability")
    plt.ylabel("Number of Samples")
    plt.xticks([0, 1], ["Non-Potable", "Potable"], rotation=0)
    plt.tight_layout()
    plt.savefig(folder + "/class_distribution.png")
    plt.close()

    plt.figure(figsize=(10, 5))

    df.isnull().sum().plot(kind="bar", color="skyblue")

    plt.title("Missing Values by Feature")
    plt.ylabel("Number of Missing Values")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(folder + "/missing_values.png")
    plt.close()

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        df.corr(),
        annot=len(df.columns) <= 10,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Water Quality Feature Correlations")
    plt.tight_layout()
    plt.savefig(folder + "/correlation.png")
    plt.close()

    print("Correlations with potability:")
    print(df.corr()[target].sort_values(ascending=False))

    feature = df.corr()[target].drop(target).abs().idxmax()

    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x=target, y=feature)

    plt.title(feature + " by Potability")
    plt.xlabel("Potability")
    plt.tight_layout()
    plt.savefig(folder + "/feature_distribution.png")
    plt.close()
