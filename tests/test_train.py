import pytest
from sklearn.ensemble import RandomForestClassifier
from data.dataset import load_data
from models.train import train_model
from unittest.mock import patch, MagicMock

def test_load_data():
    X_train, X_test, y_train, y_test = load_data()
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)

@patch("models.train.mlflow")
def test_train_model(mock_mlflow):
    # Mock MLflow to avoid starting real runs during unit tests
    mock_run = MagicMock()
    mock_run.info.run_id = "test_run_id"
    mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

    X_train, X_test, y_train, y_test = load_data()
    model = RandomForestClassifier(random_state=42)
    
    acc, trained_model, run_id = train_model(model, "RandomForest_Test", X_train, X_test, y_train, y_test)
    
    assert acc >= 0.0 and acc <= 1.0
    assert trained_model is not None
    assert run_id == "test_run_id"
    
    # Model validation check (accuracy > threshold, e.g., 50%)
    assert acc > 0.5, f"Model accuracy {acc} is too low!"
