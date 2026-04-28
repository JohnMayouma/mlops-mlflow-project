import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data.dataset import load_data
from utils.metrics import compute_metrics, get_confusion_matrix
from utils.logger import get_logger

logger = get_logger()

EXPERIMENT_NAME = "clf-v1"


def train_model(model, model_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name) as run:
        logger.info(f"Training {model_name}")

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        accuracy, precision = compute_metrics(y_test, preds)

        # Log params
        mlflow.log_param("model", model_name)

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)

        # Confusion matrix
        cm = get_confusion_matrix(y_test, preds)
        plt.figure()
        sns.heatmap(cm, annot=True)
        plt.title(model_name)

        artifact_path = f"{model_name}_cm.png"
        plt.savefig(artifact_path)
        mlflow.log_artifact(artifact_path)

        # Log model
        mlflow.sklearn.log_model(model, model_name)

        logger.info(f"{model_name} -> Accuracy: {accuracy}")

        return accuracy, model, run.info.run_id


def select_best_model(results):
    best = max(results, key=lambda x: x["accuracy"])
    return best


def main():
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_data()

    models = [
        ("RandomForest", RandomForestClassifier(random_state=42)),
        ("SVM", SVC(random_state=42)),
        ("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42))
    ]

    results = []

    for name, model in models:
        acc, trained_model, run_id = train_model(model, name, X_train, X_test, y_train, y_test)
        results.append({
            "name": name,
            "accuracy": acc,
            "model": trained_model,
            "run_id": run_id
        })

    best = select_best_model(results)
    logger.info(f"Best model: {best['name']} with accuracy {best['accuracy']}")

    # Register best model
    model_uri = f"runs:/{best['run_id']}/{best['name']}"
    registered_name = "clf-best"
    mlflow.register_model(model_uri=model_uri, name=registered_name)
    
    # Model Registry - Add descriptions, tags and transition to Staging
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    
    # Get the latest version of the registered model
    latest_versions = client.get_latest_versions(name=registered_name)
    if latest_versions:
        latest_version = latest_versions[-1].version
        
        # Add description and tag
        client.update_model_version(
            name=registered_name,
            version=latest_version,
            description="Meilleur modèle de classification pour recommandation"
        )
        client.set_model_version_tag(
            name=registered_name,
            version=latest_version,
            key="type",
            value="classifier"
        )
        
        # Transition to Staging
        client.transition_model_version_stage(
            name=registered_name,
            version=latest_version,
            stage="Staging",
            archive_existing_versions=True
        )
        logger.info(f"Model {registered_name} version {latest_version} transitioned to Staging.")

if __name__ == "__main__":
    main()