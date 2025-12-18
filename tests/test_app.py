# tests/test_app.py
import json
import pytest

def test_index_page(client):
    """Test that the main page loads correctly."""
    response = client.get('/')
    assert response.status_code == 200
    assert b"Heart Disease" in response.data  # Check for a keyword in the template

def test_predict_endpoint_json(client):
    """Test the /predict endpoint with JSON input."""
    # Example data matching the expected features
    test_data = {
        "age": 52, "sex": 1, "cpt": 0, "trestbps": 125,
        "chol": 212, "fbs": 0, "restecg": 1, "thalach": 168,
        "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3
    }
    response = client.post('/predict', data=json.dumps(test_data), content_type='application/json')
    assert response.status_code == 200
    json_data = response.get_json()
    assert "prediction" in json_data
    assert isinstance(json_data["prediction"], int)

def test_missing_feature(client):
    """Test that a missing feature returns a 400 error."""
    test_data = {
        "age": 52, "sex": 1, "cpt": 0, "trestbps": 125,
        "chol": 212, "fbs": 0, "restecg": 1, "thalach": 168,
        "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 2
        # "thal" is missing
    }
    response = client.post('/predict', data=json.dumps(test_data), content_type='application/json')
    assert response.status_code == 400
    json_data = response.get_json()
    assert "error" in json_data
    assert "Missing feature: thal" in json_data["error"]

def test_invalid_value(client):
    """Test that a non-numeric value returns a 400 error."""
    test_data = {
        "age": 52, "sex": 1, "cpt": 0, "trestbps": "invalid",
        "chol": 212, "fbs": 0, "restecg": 1, "thalach": 168,
        "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3
    }
    response = client.post('/predict', data=json.dumps(test_data), content_type='application/json')
    assert response.status_code == 400
    json_data = response.get_json()
    assert "error" in json_data
    assert "Invalid value for trestbps" in json_data["error"]
