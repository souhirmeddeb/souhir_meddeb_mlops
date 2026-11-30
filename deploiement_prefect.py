"""Déploiements Prefect pour automatiser le pipeline ML."""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    install_flow,
    clean_flow,
    code_flow,
)


def main():
    """Créer et démarrer les sept déploiements Prefect."""

    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=Cron("0 2 * * *", timezone="Africa/Tunis"),
    )

    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=Cron("0 3 * * 1", timezone="Africa/Tunis"),
    )

    predict_deployment = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedule=Cron("0 * * * *", timezone="Africa/Tunis"),
    )

    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
    )

    install_deployment = install_flow.to_deployment(
        name="ml-pipeline-install",
    )

    clean_deployment = clean_flow.to_deployment(
        name="ml-pipeline-clean",
    )

    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code",
    )

    serve(
        all_deployment,
        train_deployment,
        predict_deployment,
        evaluate_deployment,
        install_deployment,
        clean_deployment,
        code_deployment,
    )


if __name__ == "__main__":
    main()
