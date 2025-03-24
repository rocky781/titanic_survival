"""
Model Training Module for Titanic Survival Prediction
Handles model training and evaluation
"""

import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


def split_data(df, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets
    
    Args:
        df: Preprocessed DataFrame
        test_size: Proportion of data for testing
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler
    
    Args:
        X_train: Training features
        X_test: Testing features
        
    Returns:
        Scaled X_train and X_test
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression model
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained model
    """
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators=100):
    """
    Train Random Forest model
    
    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees
        
    Returns:
        Trained model
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train, n_estimators=100):
    """
    Train Gradient Boosting model
    
    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of estimators
        
    Returns:
        Trained model
    """
    model = GradientBoostingClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    results = {
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix,
        'classification_report': class_report
    }
    
    return results


def cross_validate_model(model, X, y, cv=5):
    """
    Perform cross-validation
    
    Args:
        model: Model to validate
        X: Features
        y: Labels
        cv: Number of folds
        
    Returns:
        Array of cross-validation scores
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    return scores


def print_evaluation_results(results):
    """
    Print evaluation results
    
    Args:
        results: Dictionary with evaluation metrics
    """
    print("=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\nAccuracy: {results['accuracy']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])
    print(f"\nClassification Report:")
    print(results['classification_report'])


def compare_models(X_train, y_train, X_test, y_test):
    """
    Compare multiple models
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary with model results
    """
    models = {
        'Logistic Regression': train_logistic_regression(X_train, y_train),
        'Random Forest': train_random_forest(X_train, y_train),
        'Gradient Boosting': train_gradient_boosting(X_train, y_train)
    }
    
    results = {}
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    for name, model in models.items():
        eval_results = evaluate_model(model, X_test, y_test)
        results[name] = eval_results
        print(f"\n{name}:")
        print(f"  Accuracy: {eval_results['accuracy']:.4f}")
    
    return results


def save_model(model, scaler, model_path='model.pkl', scaler_path='scaler.pkl'):
    """
    Save trained model and scaler
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        model_path: Path to save model
        scaler_path: Path to save scaler
    """
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")


def load_model(model_path='model.pkl', scaler_path='scaler.pkl'):
    """
    Load trained model and scaler
    
    Args:
        model_path: Path to model file
        scaler_path: Path to scaler file
        
    Returns:
        model, scaler
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    return model, scaler


if __name__ == "__main__":
    from data_loader import load_train_data
    from data_preprocessing import preprocess_data
    
    # Load and preprocess data
    df = load_train_data('train.csv')
    df = preprocess_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(df)
    
    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Compare models
    results = compare_models(X_train_scaled, y_train, X_test_scaled, y_test)
