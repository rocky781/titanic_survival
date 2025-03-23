"""
Feature importance analysis for Titanic Survival Prediction
"""

import pandas as pd
import numpy as np


def get_feature_importance(model, feature_names):
    """
    Get feature importance from trained model
    
    Args:
        model: Trained model with feature_importances_
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature importance
    """
    importance = model.feature_importances_
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    return df


def analyze_survival_factors(df):
    """
    Analyze key factors affecting survival
    
    Args:
        df: DataFrame with survival data
        
    Returns:
        Dictionary with analysis results
    """
    factors = {}
    
    # Gender impact
    factors['gender'] = df.groupby('Sex')['Survived'].mean()
    
    # Class impact
    factors['class'] = df.groupby('Pclass')['Survived'].mean()
    
    # Age impact
    factors['age'] = df.groupby(pd.cut(df['Age'], bins=[0, 12, 18, 35, 50, 100]))['Survived'].mean()
    
    return factors


if __name__ == "__main__":
    from data_loader import load_train_data
    from data_preprocessing import preprocess_data
    
    df = load_train_data('train.csv')
    df = preprocess_data(df)
    
    print("Survival Factors Analysis:")
    print(analyze_survival_factors(df))
