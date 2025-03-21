"""
Configuration settings for Titanic Survival Prediction
"""

# Data configuration
DATA_CONFIG = {
    'train_file': 'train.csv',
    'test_file': 'test.csv',
    'test_size': 0.2,
    'random_state': 42
}

# Model configuration
MODEL_CONFIG = {
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': 42
    },
    'random_forest': {
        'n_estimators': 100,
        'random_state': 42
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'random_state': 42
    }
}

# Preprocessing configuration
PREPROCESSING_CONFIG = {
    'fill_age_by_title': True,
    'fill_embarked_mode': True,
    'fill_fare_median': True,
    'create_family_size': True,
    'encode_sex': True,
    'encode_embarked': True
}

# Cross-validation
CV_CONFIG = {
    'n_folds': 5,
    'scoring': 'accuracy'
}
