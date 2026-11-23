"""Prefect orchestration for the customer churn machine learning pipeline."""

import argparse
import subprocess  # nosec B404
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
# TASK 1: INSTALL DEPENDENCIES
# ==========================================


@task(name="Install Dependencies")
def install_dependencies():
    """Install project dependencies from requirements.txt."""
    print("Installing project dependencies...")

    subprocess.run(  # nosec B603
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
# TASK 2: CODE FORMATTING
# ==========================================


@task(name="Format Code")
def format_code():
    """Format Python files using Black."""
    print("Formatting Python files...")

    subprocess.run(  # nosec B603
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
# TASK 3: CODE QUALITY
# ==========================================


@task(name="Code Quality")
def check_code_quality():
    """Analyze code quality using Pylint."""
    print("Checking code quality with Pylint...")

    subprocess.run(  # nosec B603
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
# TASK 4: CODE SECURITY
# ==========================================


@task(name="Code Security")
def check_security():
    """Scan Python files for security issues using Bandit."""
    print("Scanning Python files with Bandit...")

    subprocess.run(  # nosec B603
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
# TASK 5: UNIT TESTS
# ==========================================


@task(name="Run Unit Tests")
def run_tests():
    """Execute unit tests using Pytest."""
    print("Running unit tests...")

    subprocess.run(  # nosec B603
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
# TASK 6: PREPARE DATA
# ==========================================


@task(name="Prepare Data")
def prepare_data_task():
    """Prepare and return training and testing datasets."""
    return prepare_data()


# ==========================================
# TASK 7: TRAIN MODEL
# ==========================================


@task(name="Train Model")
def train_model_task(x_train, y_train):
    """Train the Random Forest model."""
    return train_model(x_train, y_train)


# ==========================================
# TASK 8: SAVE MODEL
# ==========================================


@task(name="Save Model")
def save_model_task(model):
    """Save the trained model to disk."""
    save_model(model)
    return True


# ==========================================
# TASK 9: LOAD MODEL
# ==========================================


@task(name="Load Model")
def load_model_task():
    """Load the previously saved model."""
    return load_model()


# ==========================================
# TASK 10: EVALUATE MODEL
# ==========================================


@task(name="Evaluate Model")
def evaluate_model_task(model, x_test, y_test):
    """Evaluate the model and return its accuracy."""
    accuracy = evaluate_model(model, x_test, y_test)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    return accuracy


# ==========================================
# FLOW 1: CODE
# ==========================================


@flow(name="code")
def code_flow():
    """Run formatting, quality, security and unit tests."""
    format_code()
    check_code_quality()
    check_security()
    run_tests()


# ==========================================
# FLOW 2: TRAIN
# ==========================================


@flow(name="train")
def train_flow():
    """Prepare data, train the model and save it."""
    x_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(x_train, y_train)
    save_model_task(model)

    print("Training flow completed.")

    return model


# ==========================================
# FLOW 3: EVALUATE
# ==========================================


@flow(name="evaluate")
def evaluate_flow():
    """Load the saved model and evaluate its performance."""
    _, x_test, _, y_test = prepare_data_task()

    model = load_model_task()
    accuracy = evaluate_model_task(model, x_test, y_test)

    print(f"Evaluation flow completed: {accuracy:.4f}")

    return accuracy


# ==========================================
# FLOW 4: ALL
# ==========================================


@flow(name="all")
def all_flow():
    """Execute the complete code and machine learning pipeline."""
    print("\n===== STEP 1: INSTALL DEPENDENCIES =====")
    install_dependencies()

    print("\n===== STEP 2: CODE AUTOMATION =====")
    code_flow()

    print("\n===== STEP 3: DATA PREPARATION =====")
    x_train, x_test, y_train, y_test = prepare_data_task()

    print("\n===== STEP 4: MODEL TRAINING =====")
    model = train_model_task(x_train, y_train)

    print("\n===== STEP 5: SAVE MODEL =====")
    save_model_task(model)

    print("\n===== STEP 6: MODEL EVALUATION =====")
    accuracy = evaluate_model_task(model, x_test, y_test)

    print("\n===== COMPLETE PIPELINE FINISHED =====")
    print(f"Final Accuracy: {accuracy * 100:.2f}%")

    return accuracy


# ==========================================
# MAIN ENTRY POINT
# ==========================================


def main():
    """Parse arguments and execute the selected Prefect flow."""
    parser = argparse.ArgumentParser(
        description="Prefect ML Pipeline - Churn Prediction"
    )

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code"],
        required=True,
        help="Select the Prefect flow to execute",
    )

    args = parser.parse_args()

    flows = {
        "all": all_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "code": code_flow,
    }

    flows[args.flow]()


if __name__ == "__main__":
    main()
