# src/app.py
import os
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, abort

def create_app():
    """Creates and configures a Flask application instance."""
    app = Flask(__name__, instance_relative_config=True)

    # Correctly locate the model file relative to the src directory
    # app.root_path is the path to the 'src' directory
    model_path = os.path.join(app.root_path, '..', 'heart_stacking_pipeline.joblib')

    try:
        app.model = joblib.load(model_path)
        app.logger.info(f"✅ Model loaded successfully from '{model_path}'")
    except FileNotFoundError:
        app.logger.error(f"❌ Model file not found at {model_path}")
        raise
    except Exception as e:
        app.logger.error(f"Error loading model: {e}")
        raise RuntimeError(f"Error loading model: {e}")

    # --- Feature Order ---
    FEATURE_ORDER = [
        "age", "sex", "cpt", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak", "slope",
        "ca", "thal"
    ]

    # --- Utility: Validate and Parse Inputs ---
    def parse_input(data_source):
        """
        Parse input features from form or JSON and convert to numpy array.
        Raises ValueError if any input is missing or invalid.
        """
        values = []
        for feature in FEATURE_ORDER:
            if feature not in data_source:
                raise ValueError(f"Missing feature: {feature}")
            val = data_source[feature]
            try:
                values.append(float(val))
            except ValueError:
                raise ValueError(f"Invalid value for {feature}: {val}")
        return np.array([values])

    # --- ROUTES ---
    @app.route("/")
    def main_index():
        """Landing page"""
        return render_template("mainindex.html", prediction=None)

    @app.route("/predict", methods=["POST"])
    def predict():
        """Predict endpoint (supports both HTML form & JSON)"""
        try:
            input_data = request.get_json() if request.is_json else request.form
            data = parse_input(input_data)
            prediction = app.model.predict(data)
            result = int(prediction[0])

            if not request.is_json:
                return render_template("result.html", prediction=result)
            return jsonify({"prediction": result})

        except ValueError as ve:
            return jsonify({"error": str(ve)}), 400
        except Exception as e:
            app.logger.error(f"Prediction error: {e}")
            return jsonify({"error": "An internal error occurred"}), 500

    @app.route("/<page>")
    def render_page(page):
        """
        Dynamically render any template under 'templates/' without repeating routes.
        """
        try:
            return render_template(f"{page}.html", prediction=None)
        except Exception:
            abort(404)

    return app

# Entry point for Gunicorn
app = create_app()
