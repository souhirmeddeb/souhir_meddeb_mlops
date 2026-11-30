import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def create_dataset(path, rows=10):
    """Create a small valid churn dataset for testing."""
    data = pd.DataFrame(
        {
            "RowNumber": range(1, rows + 1),
            "CustomerId": range(1001, 1001 + rows),
            "Surname": ["Smith"] * rows,
            "Geography": ["France"] * rows,
            "Gender": ["Male", "Female"] * (rows // 2),
            "CreditScore": [600 + i for i in range(rows)],
            "Age": [25 + i for i in range(rows)],
            "Tenure": [2 + i % 5 for i in range(rows)],
            "Balance": [1000 + i * 100 for i in range(rows)],
            "NumOfProducts": [1 + i % 2 for i in range(rows)],
            "HasCrCard": [1] * rows,
            "IsActiveMember": [i % 2 for i in range(rows)],
            "EstimatedSalary": [30000 + i * 1000 for i in range(rows)],
            "Exited": [i % 2 for i in range(rows)],
        }
    )
    data.to_csv(path, index=False)


# 1. LOAD DATA


def test_load_data_normal(tmp_path):
    path = tmp_path / "data.csv"
    create_dataset(path)

    data = load_data(str(path))

    assert not data.empty
    assert len(data) == 10


def test_load_data_missing_file(tmp_path):
    path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_data(str(path))


# 2. PREPARE DATA


def test_prepare_data_normal(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    create_dataset(path)
    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = prepare_data(str(path))

    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_empty_dataset(tmp_path, monkeypatch):
    path = tmp_path / "empty.csv"
    create_dataset(path, rows=0)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError):
        prepare_data(str(path))


# 3. TRAIN MODEL


def test_train_model_normal():
    x_train = np.array(
        [
            [20, 100],
            [25, 120],
            [50, 300],
            [55, 320],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_train_model_empty_data():
    x_train = np.empty((0, 2))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)


# 4. EVALUATE MODEL


def test_evaluate_model_normal():
    x_train = np.array(
        [
            [20, 100],
            [25, 120],
            [50, 300],
            [55, 320],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)
    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1


def test_evaluate_model_mismatched_data():
    x_train = np.array(
        [
            [20, 100],
            [25, 120],
            [50, 300],
            [55, 320],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)

    with pytest.raises(ValueError):
        evaluate_model(model, x_train, np.array([0, 1]))


# 5. SAVE MODEL


def test_save_model_normal(tmp_path):
    x_train = np.array(
        [
            [20, 100],
            [25, 120],
            [50, 300],
            [55, 320],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)
    path = tmp_path / "model.joblib"

    save_model(model, str(path))

    assert path.exists()


def test_save_model_invalid_path(tmp_path):
    x_train = np.array(
        [
            [20, 100],
            [25, 120],
            [50, 300],
            [55, 320],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)
    path = tmp_path / "missing" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(model, str(path))


# 6. LOAD MODEL


def test_load_model_normal(tmp_path):
    x_train = np.array(
        [
            [20, 100],
            [25, 120],
            [50, 300],
            [55, 320],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    model = train_model(x_train, y_train)
    path = tmp_path / "model.joblib"

    save_model(model, str(path))
    loaded_model = load_model(str(path))

    assert loaded_model is not None
    assert hasattr(loaded_model, "predict")


def test_load_model_missing_file(tmp_path):
    path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(str(path))
