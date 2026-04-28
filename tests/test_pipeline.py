import pytest
from unittest.mock import patch, MagicMock
from models.train import main

@patch("models.train.mlflow")
@patch("models.train.MlflowClient")
def test_full_pipeline(mock_mlflow_client_class, mock_mlflow):
    # Mock MLflow run for start_run context manager
    mock_run = MagicMock()
    mock_run.info.run_id = "integration_test_run_id"
    mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

    # Mock MlflowClient
    mock_client = MagicMock()
    mock_mlflow_client_class.return_value = mock_client
    
    mock_version = MagicMock()
    mock_version.version = "1"
    mock_client.get_latest_versions.return_value = [mock_version]

    # Execute main pipeline
    try:
        main()
        success = True
    except Exception as e:
        success = False
        print(f"Pipeline failed: {e}")
        
    assert success, "The integration pipeline raised an exception."
    
    # Verify that the model was registered
    mock_mlflow.register_model.assert_called()
    
    # Verify that the stage was transitioned
    mock_client.transition_model_version_stage.assert_called()