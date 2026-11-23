import numpy as np

from model_pipeline import train_model, evaluate_model


def test_train_model():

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


def test_evaluate_model():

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

    accuracy = evaluate_model(
        model,
        x_train,
        y_train,
    )

    assert 0 <= accuracy <= 1
