"""
Data Loading Module for Titanic Survival Prediction
Handles loading and initial exploration of Titanic dataset
"""

import pandas as pd
import numpy as np


def load_train_data(file_path='train.csv'):
    """
    Load training data from CSV file
    
    Args:
        file_path: Path to the training CSV file
        
    Returns:
        DataFrame with training data
    """
    df = pd.read_csv(file_path)
    return df


def load_test_data(file_path='test.csv'):
    """
    Load test data from CSV file
    
    Args:
        file_path: Path to the test CSV file
        
    Returns:
        DataFrame with test data
    """
    df = pd.read_csv(file_path)
    return df


def get_data_info(df):
    """
    Get basic information about the dataset
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        Dictionary with data information
    """
    info = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes,
        'missing_values': df.isnull().sum(),
        'head': df.head()
    }
    return info


def print_data_info(df):
    """
    Print detailed information about the dataset
    
    Args:
        df: DataFrame to analyze
    """
    print("=" * 60)
    print("DATA INFORMATION")
    print("=" * 60)
    
    print(f"\nDataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\nColumn Names and Data Types:")
    print(df.dtypes)
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    print("\nFirst 5 Rows:")
    print(df.head())
    
    print("\nBasic Statistics:")
    print(df.describe())


if __name__ == "__main__":
    # Load and explore training data
    train_df = load_train_data('train.csv')
    print_data_info(train_df)
