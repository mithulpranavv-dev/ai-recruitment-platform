from recruitment.model import explain, train


def main():
    model, metrics = train(save=True)
    print("Model saved to models/hiring_model.joblib")
    print("Accuracy:", round(metrics["accuracy"], 3))
    print("ROC AUC:", round(metrics["roc_auc"], 3))
    print("Rows:", metrics["train_rows"], "train,", metrics["test_rows"], "test")
    print()
    print("Feature weights")
    print(explain(model).round(3).to_string())


if __name__ == "__main__":
    main()
