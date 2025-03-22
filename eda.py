"""
Exploratory Data Analysis Module for Titanic Survival Prediction
Analyzes patterns and relationships in the dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def get_survival_distribution(df):
    """
    Get distribution of survivors vs non-survivors
    
    Args:
        df: DataFrame with 'Survived' column
        
    Returns:
        Series with survival counts
    """
    return df['Survived'].value_counts()


def get_survival_rate(df):
    """
    Calculate overall survival rate
    
    Args:
        df: DataFrame with 'Survived' column
        
    Returns:
        Float with survival rate
    """
    return df['Survived'].mean() * 100


def survival_by_gender(df):
    """
    Analyze survival rates by gender
    
    Args:
        df: DataFrame with 'Sex' and 'Survived' columns
        
    Returns:
        DataFrame with survival rates by gender
    """
    return df.groupby('Sex')['Survived'].mean() * 100


def survival_by_pclass(df):
    """
    Analyze survival rates by passenger class
    
    Args:
        df: DataFrame with 'Pclass' and 'Survived' columns
        
    Returns:
        DataFrame with survival rates by class
    """
    return df.groupby('Pclass')['Survived'].mean() * 100


def survival_by_age(df):
    """
    Analyze survival rates by age groups
    
    Args:
        df: DataFrame with 'Age' and 'Survived' columns
        
    Returns:
        DataFrame with survival rates by age group
    """
    age_groups = pd.cut(df['Age'], bins=[0, 12, 18, 35, 50, 100], 
                        labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])
    return df.groupby(age_groups)['Survived'].mean() * 100


def plot_survival_distribution(df, save_path=None):
    """
    Plot survival distribution
    
    Args:
        df: DataFrame with 'Survived' column
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(8, 6))
    colors = ['salmon', 'lightgreen']
    labels = ['Not Survived', 'Survived']
    plt.pie(df['Survived'].value_counts(), labels=labels, autopct='%1.1f%%', 
             colors=colors, startangle=90)
    plt.title('Survival Distribution')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def plot_survival_by_gender(df, save_path=None):
    """
    Plot survival by gender
    
    Args:
        df: DataFrame with 'Sex' and 'Survived' columns
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(8, 6))
    survival_rates = df.groupby('Sex')['Survived'].mean() * 100
    survival_rates.plot(kind='bar', color=['pink', 'lightblue'])
    plt.title('Survival Rate by Gender')
    plt.xlabel('Gender')
    plt.ylabel('Survival Rate (%)')
    plt.xticks(rotation=0)
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def plot_survival_by_pclass(df, save_path=None):
    """
    Plot survival by passenger class
    
    Args:
        df: DataFrame with 'Pclass' and 'Survived' columns
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(8, 6))
    survival_rates = df.groupby('Pclass')['Survived'].mean() * 100
    survival_rates.plot(kind='bar', color=['gold', 'silver', 'bronze'])
    plt.title('Survival Rate by Passenger Class')
    plt.xlabel('Passenger Class')
    plt.ylabel('Survival Rate (%)')
    plt.xticks(rotation=0)
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def plot_age_distribution(df, save_path=None):
    """
    Plot age distribution
    
    Args:
        df: DataFrame with 'Age' and 'Survived' columns
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(10, 6))
    df[df['Survived'] == 0]['Age'].hist(bins=20, alpha=0.7, label='Not Survived', color='salmon')
    df[df['Survived'] == 1]['Age'].hist(bins=20, alpha=0.7, label='Survived', color='lightgreen')
    plt.title('Age Distribution by Survival')
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def plot_correlation_matrix(df, save_path=None):
    """
    Plot correlation matrix
    
    Args:
        df: DataFrame with numerical columns
        save_path: Optional path to save plot
    """
    plt.figure(figsize=(10, 8))
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Matrix')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def perform_eda(df):
    """
    Perform complete exploratory data analysis
    
    Args:
        df: DataFrame to analyze
    """
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Overall survival
    print(f"\nOverall Survival Rate: {get_survival_rate(df):.2f}%")
    
    # Survival by gender
    print("\nSurvival by Gender:")
    print(survival_by_gender(df))
    
    # Survival by class
    print("\nSurvival by Passenger Class:")
    print(survival_by_pclass(df))
    
    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    from data_loader import load_train_data
    
    # Load data
    df = load_train_data('train.csv')
    
    # Perform EDA
    perform_eda(df)
