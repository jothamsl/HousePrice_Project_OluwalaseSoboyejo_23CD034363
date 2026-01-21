"""
House Price Prediction Model Training Script
Name: Oluwalase Soboyejo
Matric Number: 23CD034363

This script trains a Random Forest Regressor model for house price prediction
and saves it using joblib for use in the Flask web application.

Run this script to generate the house_price_model.pkl file.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings

warnings.filterwarnings('ignore')


def load_dataset():
    """Load the house prices dataset."""
    # Try to load from various possible locations
    possible_paths = [
        'train.csv',
        '../train.csv',
        '../../train.csv',
        'data/train.csv',
        '../data/train.csv'
    ]

    for path in possible_paths:
        if os.path.exists(path):
            print(f"Loading dataset from: {path}")
            return pd.read_csv(path)

    # If dataset not found, create a sample dataset for demonstration
    print("Dataset not found. Creating sample data for demonstration...")
    np.random.seed(42)
    n_samples = 1000

    sample_data = {
        'OverallQual': np.random.randint(1, 11, n_samples),
        'GrLivArea': np.random.randint(500, 4000, n_samples),
        'TotalBsmtSF': np.random.randint(0, 2500, n_samples),
        'GarageCars': np.random.randint(0, 5, n_samples),
        'YearBuilt': np.random.randint(1900, 2024, n_samples),
        'FullBath': np.random.randint(0, 5, n_samples),
    }

    # Generate SalePrice based on features with some noise
    base_price = 50000
    sample_data['SalePrice'] = (
        base_price +
        sample_data['OverallQual'] * 15000 +
        sample_data['GrLivArea'] * 50 +
        sample_data['TotalBsmtSF'] * 30 +
        sample_data['GarageCars'] * 10000 +
        (sample_data['YearBuilt'] - 1900) * 500 +
        sample_data['FullBath'] * 8000 +
        np.random.normal(0, 20000, n_samples)
    )

    return pd.DataFrame(sample_data)


def preprocess_data(df, selected_features, target):
    """Preprocess the data: handle missing values and select features."""
    # Select only the needed columns
    df_selected = df[selected_features + [target]].copy()

    # Handle missing values with median imputation
    for col in selected_features:
        if df_selected[col].isnull().sum() > 0:
            median_value = df_selected[col].median()
            df_selected[col].fillna(median_value, inplace=True)
            print(f"Filled missing values in '{col}' with median: {median_value}")

    return df_selected


def train_model(X_train, y_train):
    """Train the Random Forest Regressor model."""
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    print("Training the model...")
    model.fit(X_train, y_train)
    print("Model training completed!")

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model and print metrics."""
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n" + "="*50)
    print("Model Evaluation Metrics")
    print("="*50)
    print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"Mean Squared Error (MSE): {mse:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    print("="*50)

    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2}


def save_model(model, scaler, features, output_path='house_price_model.pkl'):
    """Save the model, scaler, and feature list."""
    model_artifacts = {
        'model': model,
        'scaler': scaler,
        'features': features
    }

    joblib.dump(model_artifacts, output_path)
    print(f"\nModel saved successfully to: {output_path}")


def main():
    """Main function to orchestrate model training and saving."""
    print("\n" + "="*60)
    print("House Price Prediction Model Training")
    print("Name: Oluwalase Soboyejo | Matric: 23CD034363")
    print("="*60 + "\n")

    # Define features
    selected_features = [
        'OverallQual',
        'GrLivArea',
        'TotalBsmtSF',
        'GarageCars',
        'YearBuilt',
        'FullBath'
    ]
    target = 'SalePrice'

    # Load dataset
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")

    # Preprocess data
    df_processed = preprocess_data(df, selected_features, target)

    # Prepare features and target
    X = df_processed[selected_features]
    y = df_processed[target]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")

    # Train model
    model = train_model(X_train, y_train)

    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test)

    # Print feature importance
    print("\nFeature Importance:")
    importance_df = pd.DataFrame({
        'Feature': selected_features,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)

    for _, row in importance_df.iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.4f}")

    # Save model
    save_model(model, scaler, selected_features)

    # Test loading the model
    print("\nVerifying model can be loaded...")
    loaded = joblib.load('house_price_model.pkl')
    print("Model loaded successfully!")

    # Test prediction
    sample = pd.DataFrame([{
        'OverallQual': 7,
        'GrLivArea': 1500,
        'TotalBsmtSF': 1000,
        'GarageCars': 2,
        'YearBuilt': 2005,
        'FullBath': 2
    }])

    sample_scaled = loaded['scaler'].transform(sample)
    prediction = loaded['model'].predict(sample_scaled)[0]

    print(f"\nSample Prediction Test:")
    print(f"  Input: OverallQual=7, GrLivArea=1500, TotalBsmtSF=1000")
    print(f"         GarageCars=2, YearBuilt=2005, FullBath=2")
    print(f"  Predicted Price: ${prediction:,.2f}")

    print("\n" + "="*60)
    print("Model training complete! Ready for deployment.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
