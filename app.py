"""
House Price Prediction Web Application
Name: Oluwalase Soboyejo
Matric Number: 23CD034363

This Flask application provides a web interface for predicting house prices
using a trained Random Forest Regressor model.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'house_price_model.pkl')

try:
    model_artifacts = joblib.load(MODEL_PATH)
    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    features = model_artifacts['features']
    print("Model loaded successfully!")
except FileNotFoundError:
    print(f"Warning: Model file not found at {MODEL_PATH}")
    print("Please run the model_building.ipynb notebook first to create the model.")
    model = None
    scaler = None
    features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'YearBuilt', 'FullBath']


@app.route('/')
def home():
    """Render the home page with the prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please ensure the model file exists.'
            })

        # Get form data
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form

        # Extract features from the request
        house_features = {
            'OverallQual': float(data.get('OverallQual', 0)),
            'GrLivArea': float(data.get('GrLivArea', 0)),
            'TotalBsmtSF': float(data.get('TotalBsmtSF', 0)),
            'GarageCars': float(data.get('GarageCars', 0)),
            'YearBuilt': float(data.get('YearBuilt', 0)),
            'FullBath': float(data.get('FullBath', 0))
        }

        # Validate inputs
        if house_features['OverallQual'] < 1 or house_features['OverallQual'] > 10:
            return jsonify({
                'success': False,
                'error': 'Overall Quality must be between 1 and 10.'
            })

        if house_features['GrLivArea'] <= 0:
            return jsonify({
                'success': False,
                'error': 'Living Area must be greater than 0.'
            })

        if house_features['TotalBsmtSF'] < 0:
            return jsonify({
                'success': False,
                'error': 'Basement Area cannot be negative.'
            })

        if house_features['GarageCars'] < 0 or house_features['GarageCars'] > 5:
            return jsonify({
                'success': False,
                'error': 'Garage Cars must be between 0 and 5.'
            })

        if house_features['YearBuilt'] < 1800 or house_features['YearBuilt'] > 2025:
            return jsonify({
                'success': False,
                'error': 'Year Built must be between 1800 and 2025.'
            })

        if house_features['FullBath'] < 0 or house_features['FullBath'] > 5:
            return jsonify({
                'success': False,
                'error': 'Full Bathrooms must be between 0 and 5.'
            })

        # Create DataFrame for prediction
        input_df = pd.DataFrame([house_features])

        # Ensure columns are in the correct order
        input_df = input_df[features]

        # Scale the features
        input_scaled = scaler.transform(input_df)

        # Make prediction
        predicted_price = model.predict(input_scaled)[0]

        # Format the prediction
        formatted_price = f"${predicted_price:,.2f}"

        return jsonify({
            'success': True,
            'predicted_price': formatted_price,
            'raw_price': float(predicted_price),
            'input_features': house_features
        })

    except ValueError as e:
        return jsonify({
            'success': False,
            'error': f'Invalid input value: {str(e)}'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'An error occurred: {str(e)}'
        })


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })


@app.route('/api/features')
def get_features():
    """Return information about the features used by the model."""
    feature_info = {
        'OverallQual': {
            'name': 'Overall Quality',
            'description': 'Overall material and finish quality',
            'min': 1,
            'max': 10,
            'type': 'integer'
        },
        'GrLivArea': {
            'name': 'Living Area',
            'description': 'Above grade (ground) living area in square feet',
            'min': 300,
            'max': 6000,
            'type': 'integer'
        },
        'TotalBsmtSF': {
            'name': 'Basement Area',
            'description': 'Total square feet of basement area',
            'min': 0,
            'max': 3000,
            'type': 'integer'
        },
        'GarageCars': {
            'name': 'Garage Capacity',
            'description': 'Size of garage in car capacity',
            'min': 0,
            'max': 5,
            'type': 'integer'
        },
        'YearBuilt': {
            'name': 'Year Built',
            'description': 'Original construction date',
            'min': 1800,
            'max': 2025,
            'type': 'integer'
        },
        'FullBath': {
            'name': 'Full Bathrooms',
            'description': 'Number of full bathrooms above grade',
            'min': 0,
            'max': 5,
            'type': 'integer'
        }
    }
    return jsonify(feature_info)


if __name__ == '__main__':
    # Get port from environment variable (for deployment) or use 5000
    port = int(os.environ.get('PORT', 5000))

    # Run the Flask app
    app.run(host='0.0.0.0', port=port, debug=False)
