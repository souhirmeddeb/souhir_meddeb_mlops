"""Command-line interface for the customer churn prediction pipeline."""

import argparse

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def run_all_pipeline():
    """Execute the complete machine learning pipeline."""
    print("\n===== STEP 1: LOAD DATA =====")
    data = load_data()
    print(data.head())

    print("\n===== STEP 2: PREPARE DATA =====")
    x_train, x_test, y_train, y_test = prepare_data()

    print("\n===== STEP 3: TRAIN MODEL =====")
    model = train_model(x_train, y_train)

    print("\n===== STEP 4: EVALUATE MODEL =====")
    accuracy = evaluate_model(model, x_test, y_test)

    print("\n===== STEP 5: SAVE MODEL =====")
    save_model(model)

    print("\n===== PIPELINE COMPLETED =====")
    print(f"Final Accuracy: {accuracy * 100:.2f}%")


def run_training():
    """Prepare the data and train a model."""
    print("\n===== TRAIN MODEL =====")
    x_train, _, y_train, _ = prepare_data()
    train_model(x_train, y_train)
    print("Model trained successfully.")


def run_training_and_save():
    """Train a model and save it to disk."""
    print("\n===== TRAIN AND SAVE MODEL =====")
    x_train, _, y_train, _ = prepare_data()
    model = train_model(x_train, y_train)
    save_model(model)
    print("Model trained and saved successfully.")


def run_evaluation():
    """Load the saved model and evaluate its performance."""
    print("\n===== EVALUATE MODEL =====")
    _, x_test, _, y_test = prepare_data()
    model = load_model()
    accuracy = evaluate_model(model, x_test, y_test)
    print(f"Final Accuracy: {accuracy * 100:.2f}%")


def run_prediction():
    """Generate predictions using the saved model."""
    print("\n===== MAKE PREDICTIONS =====")
    _, x_test, _, _ = prepare_data()
    model = load_model()
    predictions = model.predict(x_test)
    print("First 10 predictions:")
    print(predictions[:10])


def create_parser():
    """Create and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Machine Learning Pipeline - Churn Prediction"
    )

    parser.add_argument("--charger", action="store_true", help="Load the dataset")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the saved model")
    parser.add_argument("--predict", action="store_true", help="Make predictions")
    parser.add_argument(
        "--all", action="store_true", help="Execute the complete ML pipeline"
    )

    return parser


def main():
    """Parse arguments and execute the requested pipeline operations."""
    parser = create_parser()
    args = parser.parse_args()

    if args.all:
        run_all_pipeline()
        return

    if args.charger:
        print("\n===== LOAD DATA =====")
        data = load_data()
        print(data.head())

    if args.prepare:
        print("\n===== PREPARE DATA =====")
        prepare_data()
        print("Data prepared successfully.")

    if args.train:
        run_training()

    if args.save:
        run_training_and_save()

    if args.evaluate:
        run_evaluation()

    if args.load:
        print("\n===== LOAD SAVED MODEL =====")
        load_model()
        print("Model loaded successfully.")

    if args.predict:
        run_prediction()

    if not any(vars(args).values()):
        parser.print_help()


if __name__ == "__main__":
    main()
