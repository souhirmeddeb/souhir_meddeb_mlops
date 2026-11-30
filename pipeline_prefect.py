"""Prefect orchestration for the customer churn ML pipeline."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

PROJECT_DIR = Path(__file__).resolve().parent

PYTHON_FILES = [
    "main.py",
    "model_pipeline.py",
    "pipeline_prefect.py",
]


# ==========================================
# TASK 1: UPDATE GIT REPOSITORY
# ==========================================


@task(name="Update Git Repository")
def update_repository():
    """Pull the latest project version from GitHub."""

    print("Updating Git repository...")

    subprocess.run(
        ["git", "pull", "origin", "main"],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Repository updated successfully.")


# ==========================================
# TASK 2: INSTALL DEPENDENCIES
# ==========================================


@task(name="Install Dependencies")
def install_dependencies():
    """Install project dependencies."""

    print("Installing dependencies...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Dependencies installed successfully.")


# ==========================================
# TASK 3: FORMAT CODE
# ==========================================


@task(name="Format Code")
def format_code():
    """Format Python files using Black."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            *PYTHON_FILES,
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Code formatting completed.")


# ==========================================
# TASK 4: CODE QUALITY
# ==========================================


@task(name="Code Quality")
def check_code_quality():
    """Analyze code quality using Pylint."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pylint",
            *PYTHON_FILES,
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Code quality check completed.")


# ==========================================
# TASK 5: CODE SECURITY
# ==========================================


@task(name="Code Security")
def check_security():
    """Scan Python files using Bandit."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            *PYTHON_FILES,
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Security scan completed.")


# ==========================================
# TASK 6: UNIT TESTS
# ==========================================


@task(name="Run Unit Tests")
def run_tests():
    """Execute unit tests using Pytest."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_pipeline.py",
            "-v",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

    print("Unit tests completed successfully.")


# ==========================================
# TASK 7: PREPARE DATA
# ==========================================


@task(name="Prepare Data")
def prepare_data_task():
    """Prepare training and testing datasets."""

    return prepare_data()


# ==========================================
# TASK 8: TRAIN MODEL
# ==========================================


@task(name="Train Model")
def train_model_task(x_train, y_train):
    """Train the Random Forest model."""

    return train_model(x_train, y_train)


# ==========================================
# TASK 9: SAVE MODEL
# ==========================================


@task(name="Save Model")
def save_model_task(model):
    """Save the trained model."""

    save_model(model)
    return True


# ==========================================
# TASK 10: LOAD MODEL
# ==========================================


@task(name="Load Model")
def load_model_task():
    """Load the saved model."""

    return load_model()


# ==========================================
# TASK 11: EVALUATE MODEL
# ==========================================


@task(name="Evaluate Model")
def evaluate_model_task(model, x_test, y_test):
    """Evaluate model accuracy."""

    accuracy = evaluate_model(model, x_test, y_test)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    return accuracy


# ==========================================
# TASK 12: MAKE PREDICTIONS
# ==========================================


@task(name="Make Predictions")
def predict_model_task(model, x_test):
    """Generate predictions using the model."""

    predictions = model.predict(x_test)

    print("First 10 predictions:")
    print(predictions[:10])

    return predictions


# ==========================================
# TASK 13: CLEAN PROJECT
# ==========================================


@task(name="Clean Project")
def clean_project():
    """Remove temporary Python files and caches."""

    import shutil

    cache_dirs = [
        PROJECT_DIR / "__pycache__",
        PROJECT_DIR / "tests" / "__pycache__",
        PROJECT_DIR / ".pytest_cache",
    ]

    for directory in cache_dirs:
        if directory.exists():
            shutil.rmtree(directory)

    print("Temporary files cleaned successfully.")


# ==========================================
# FLOW 1: CODE
# ==========================================


@flow(name="code")
def code_flow():
    """Run code formatting, quality, security and tests."""

    format_code()
    check_code_quality()
    check_security()
    run_tests()


# ==========================================
# FLOW 2: INSTALL
# ==========================================


@flow(name="install")
def install_flow():
    """Install project dependencies."""

    install_dependencies()


# ==========================================
# FLOW 3: CLEAN
# ==========================================


@flow(name="clean")
def clean_flow():
    """Clean temporary project files."""

    clean_project()


# ==========================================
# FLOW 4: TRAIN
# ==========================================


@flow(name="train")
def train_flow():
    """Prepare data, train and save the model."""

    x_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    print("Training flow completed.")

    return model


# ==========================================
# FLOW 5: EVALUATE
# ==========================================


@flow(name="evaluate")
def evaluate_flow():
    """Load the model and evaluate its performance."""

    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()

    accuracy = evaluate_model_task(
        model,
        x_test,
        y_test,
    )

    print(f"Evaluation completed: {accuracy:.4f}")

    return accuracy


# ==========================================
# FLOW 6: PREDICT
# ==========================================


@flow(name="predict")
def predict_flow():
    """Load the saved model and generate predictions."""

    print("Starting prediction flow...")

    _, x_test, _, _ = prepare_data_task()

    model = load_model_task()

    predictions = predict_model_task(
        model,
        x_test,
    )

    print("Prediction flow completed.")

    return predictions


# ==========================================
# FLOW 7: ALL
# ==========================================


@flow(name="all")
def all_flow():
    """Execute the complete ML pipeline."""

    print("\n===== STEP 1: UPDATE GIT REPOSITORY =====")
    update_repository()

    print("\n===== STEP 2: INSTALL DEPENDENCIES =====")
    install_dependencies()

    print("\n===== STEP 3: CODE AUTOMATION =====")
    code_flow()

    print("\n===== STEP 4: PREPARE DATA =====")
    x_train, x_test, y_train, y_test = prepare_data_task()

    print("\n===== STEP 5: TRAIN MODEL =====")
    model = train_model_task(x_train, y_train)

    print("\n===== STEP 6: SAVE MODEL =====")
    save_model_task(model)

    print("\n===== STEP 7: EVALUATE MODEL =====")
    accuracy = evaluate_model_task(
        model,
        x_test,
        y_test,
    )

    print("\n===== PIPELINE COMPLETED =====")
    print(f"Final Accuracy: {accuracy * 100:.2f}%")

    return accuracy


# ==========================================
# MAIN ENTRY POINT
# ==========================================


def main():
    """Parse arguments and execute the selected flow."""

    parser = argparse.ArgumentParser(
        description="Prefect ML Pipeline - Churn Prediction"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "evaluate",
            "predict",
            "code",
            "install",
            "clean",
        ],
        required=True,
        help="Select the Prefect flow to execute",
    )

    args = parser.parse_args()

    flows = {
        "all": all_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "predict": predict_flow,
        "code": code_flow,
        "install": install_flow,
        "clean": clean_flow,
    }

    flows[args.flow]()


if __name__ == "__main__":
    main()
