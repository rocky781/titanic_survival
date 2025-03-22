"""
Data Preprocessing Module for Titanic Survival Prediction
Handles data cleaning and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


def handle_missing_age(df):
    """
    Fill missing Age values based on title extracted from Name
    
    Args:
        df: DataFrame with 'Name' and 'Age' columns
        
    Returns:
        DataFrame with filled Age values
    """
    df = df.copy()
    
    # Extract title from name
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    
    # Group rare titles
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
        'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
        'Capt': 'Rare', 'Sir': 'Rare'
    }
    df['Title'] = df['Title'].map(title_mapping)
    df['Title'] = df['Title'].fillna('Rare')
    
    # Fill missing age with median for each title
    for title in df['Title'].unique():
        median_age = df[df['Title'] == title]['Age'].median()
        if pd.isna(median_age):
            median_age = df['Age'].median()
        df.loc[(df['Age'].isnull()) & (df['Title'] == title), 'Age'] = median_age
    
    return df


def handle_missing_embarked(df):
    """
    Fill missing Embarked values with most common port
    
    Args:
        df: DataFrame with 'Embarked' column
        
    Returns:
        DataFrame with filled Embarked values
    """
    df = df.copy()
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    return df


def handle_missing_fare(df):
    """
    Fill missing Fare values with median
    
    Args:
        df: DataFrame with 'Fare' column
        
    Returns:
        DataFrame with filled Fare values
    """
    df = df.copy()
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    return df


def create_age_groups(df):
    """
    Create age group categories
    
    Args:
        df: DataFrame with 'Age' column
        
    Returns:
        DataFrame with AgeGroup column
    """
    df = df.copy()
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 50, 100], 
                            labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])
    return df


def create_family_size(df):
    """
    Create family size feature from SibSp and Parch
    
    Args:
        df: DataFrame with 'SibSp' and 'Parch' columns
        
    Returns:
        DataFrame with FamilySize column
    """
    df = df.copy()
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Create family category
    df['FamilyCategory'] = pd.cut(df['FamilySize'], bins=[0, 1, 4, 100], 
                                  labels=['Alone', 'Small', 'Large'])
    return df


def encode_sex(df):
    """
    Encode Sex column to numerical values
    
    Args:
        df: DataFrame with 'Sex' column
        
    Returns:
        DataFrame with encoded Sex
    """
    df = df.copy()
    df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
    return df


def encode_embarked(df):
    """
    Encode Embarked column to numerical values
    
    Args:
        df: DataFrame with 'Embarked' column
        
    Returns:
        DataFrame with encoded Embarked
    """
    df = df.copy()
    df['Embarked'] = LabelEncoder().fit_transform(df['Embarked'])
    return df


def drop_columns(df, columns):
    """
    Drop unnecessary columns
    
    Args:
        df: DataFrame to drop columns from
        columns: List of column names to drop
        
    Returns:
        DataFrame without dropped columns
    """
    df = df.copy()
    df = df.drop(columns=columns, errors='ignore')
    return df


def preprocess_data(df, is_train=True):
    """
    Complete preprocessing pipeline
    
    Args:
        df: Raw DataFrame
        is_train: Whether this is training data
        
    Returns:
        Preprocessed DataFrame
    """
    df = df.copy()
    
    # Handle missing values
    df = handle_missing_age(df)
    df = handle_missing_embarked(df)
    df = handle_missing_fare(df)
    
    # Feature engineering
    df = create_age_groups(df)
    df = create_family_size(df)
    
    # Encode categorical variables
    df = encode_sex(df)
    df = encode_embarked(df)
    
    # Drop unnecessary columns
    columns_to_drop = ['Name', 'Ticket', 'Cabin', 'Title', 'AgeGroup', 'FamilyCategory']
    df = drop_columns(df, columns_to_drop)
    
    return df


if __name__ == "__main__":
    from data_loader import load_train_data
    
    # Load and preprocess
    df = load_train_data('train.csv')
    df = preprocess_data(df)
    
    print("Preprocessed Data:")
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
