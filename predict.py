"""
Prediction script for Titanic Survival Prediction
"""

import pickle
import pandas as pd
from data_preprocessing import preprocess_data


def load_model(model_path='model.pkl', scaler_path='scaler.pkl'):
    """Load trained model and scaler"""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def predict_survival(passenger_data, model, scaler):
    """
    Predict survival for a passenger
    
    Args:
        passenger_data: Dictionary with passenger features
        model: Trained model
        scaler: Fitted scaler
        
    Returns:
        Prediction (0 = Not Survived, 1 = Survived)
    """
    df = pd.DataFrame([passenger_data])
    
    # Make sure columns are in correct order
    expected_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize']
    df = df[expected_cols]
    
    # Scale features
    df_scaled = scaler.transform(df)
    
    # Predict
    prediction = model.predict(df_scaled)[0]
    
    return prediction


def main():
    """Interactive prediction interface"""
    print("=" * 50)
    print("TITANIC SURVIVAL PREDICTOR")
    print("=" * 50)
    
    # Load model
    model, scaler = load_model()
    
    # Example predictions
    examples = [
        {'Pclass': 1, 'Sex': 0, 'Age': 30, 'SibSp': 1, 'Parch': 0, 'Fare': 50, 'Embarked': 1, 'FamilySize': 2},
        {'Pclass': 3, 'Sex': 1, 'Age': 25, 'SibSp': 0, 'Parch': 0, 'Fare': 10, 'Embarked': 0, 'FamilySize': 1},
    ]
    
    print("\nExample Predictions:")
    for i, passenger in enumerate(examples, 1):
        pred = predict_survival(passenger, model, scaler)
        result = "SURVIVED" if pred == 1 else "NOT SURVIVED"
        print(f"Passenger {i}: {result}")


if __name__ == "__main__":
    main()
