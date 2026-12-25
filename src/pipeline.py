import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay


def run_pipeline():

    print("Loading WELFake Dataset...")

    data = pd.read_csv("data/WELFake_Dataset.csv")

    data = data.dropna(subset=["text", "label"])

    data["text"] = data["title"].fillna("") + " " + data["text"]
    data["label"] = data["label"].map({0: "FAKE", 1: "REAL"})

    X = data["text"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000)
    }

    results = []

    for name, model in models.items():

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english",
                max_features=50000
            )),
            ("model", model)
        ])

        print("\nTraining", name)

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Model": name,
            "Accuracy": accuracy
        })

        print("\nAccuracy:", accuracy)
        print(classification_report(y_test, predictions))

        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions
        )

        plt.title(name + " Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            f"outputs/plots/{name.lower().replace(' ', '_')}_confusion_matrix.png"
        )

        plt.close()

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        "outputs/reports/model_comparison.csv",
        index=False
    )

    plt.bar(result_df["Model"], result_df["Accuracy"])
    plt.title("Fake News Detection Model Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig("outputs/plots/model_comparison.png")
    plt.close()

    # Save best model
    print("\nSaving best model...")

    os.makedirs("outputs/models", exist_ok=True)

    best_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=50000
        )),
        ("model", LogisticRegression(max_iter=1000))
    ])

    best_model.fit(X_train, y_train)

    joblib.dump(
        best_model,
        "outputs/models/best_model.joblib"
    )

    print("\nFinal Model Comparison:")
    print(result_df)

    print("\nBest model saved successfully!")
    print("\nProject completed successfully!")


if __name__ == "__main__":
    run_pipeline()