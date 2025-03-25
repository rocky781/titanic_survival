"""
Test cases for Titanic Survival Prediction
"""

from data_loader import load_train_data
from data_preprocessing import preprocess_data
from model_training import split_data, scale_features, train_random_forest, evaluate_model


def test_data_loading():
    """Test that data loads correctly"""
    df = load_train_data('train.csv')
    assert df.shape[0] > 0, "Training data should have rows"
    assert df.shape[1] > 0, "Training data should have columns"
    print("Data loading test: PASSED")


def test_preprocessing():
    """Test that preprocessing works"""
    df = load_train_data('train.csv')
    df = preprocess_data(df)
    assert 'Survived' in df.columns, "Survived column should exist"
    assert df.isnull().sum().sum() == 0, "No missing values after preprocessing"
    print("Preprocessing test: PASSED")


def test_model_training():
    """Test that model trains correctly"""
    df = load_train_data('train.csv')
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    model = train_random_forest(X_train_scaled, y_train)
    results = evaluate_model(model, X_test_scaled, y_test)
    assert results['accuracy'] > 0.5, "Model should perform better than random"
    print(f"Model training test: PASSED (Accuracy: {results['accuracy']:.2f})")


def main():
    """Run all tests"""
    print("=" * 50)
    print("TITANIC SURVIVAL PREDICTION - TESTS")
    print("=" * 50)
    
    test_data_loading()
    test_preprocessing()
    test_model_training()
    
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
