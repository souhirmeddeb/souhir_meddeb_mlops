"""Déploiements Prefect pour automatiser le pipeline ML."""

from prefect import serve

from pipeline_prefect import all_flow, train_flow


def main():
    """Créer et démarrer les déploiements Prefect."""

    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 0 * * *",
    )

    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        cron="0 1 * * *",
    )

    serve(all_deployment, train_deployment)


if __name__ == "__main__":
    main()
