import mlflow
from mlflow.tracking import MlflowClient

from config import settings


mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

client = MlflowClient(
    tracking_uri=settings.mlflow_tracking_uri
)


def check_mlflow():
    client.search_experiments(max_results=1)
    return True


def get_or_create_experiment():
    experiment = client.get_experiment_by_name(
        settings.mlflow_experiment_name
    )

    if experiment is None:
        return client.create_experiment(
            settings.mlflow_experiment_name
        )

    return experiment.experiment_id