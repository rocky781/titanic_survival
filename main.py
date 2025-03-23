"""
Main script to run Titanic Survival Prediction pipeline
"""

from data_loader import load_train_data, load_test_data
from data_preprocessing import preprocess_data
from model_training import (
    split_data, scale_features, train_random_forest,
    evaluate_model, compare_models, save_model
)


def main():
    """
    Execute the complete Titanic survival prediction pipeline
    """
    print("=" * 60)
    print("TITANIC SURVIVAL PREDICTION - COMPLETE PIPELINE")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    train_df = load_train_data('train.csv')
    test_df = load_test_data('test.csv')
    print(f"Training data: {train_df.shape[0]} samples")
    print(f"Test data: {test_df.shape[0]} samples")
    
    # Step 2: Preprocess data
    print("\n[Step 2] Preprocessing data...")
    train_df = preprocess_data(train_df, is_train=True)
    test_df = preprocess_data(test_df, is_train=False)
    print(f"Preprocessed training data: {train_df.shape}")
    
    # Step 3: Split data
    print("\n[Step 3] Splitting data...")
    X_train, X_test, y_train, y_test = split_data(train_df)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Step 4: Scale features
    print("\n[Step 4] Scaling features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Step 5: Compare models
    print("\n[Step 5] Comparing models...")
    results = compare_models(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Step 6: Train best model
    print("\n[Step 6] Training final model...")
    best_model = train_random_forest(X_train_scaled, y_train)
    final_results = evaluate_model(best_model, X_test_scaled, y_test)
    print_evaluation_results(final_results)
    
    # Step 7: Save model
    print("\n[Step 7] Saving model...")
    save_model(best_model, scaler)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nModel is ready for predictions!")


def print_evaluation_results(results):
    """Print evaluation results"""
    print("\n" + "=" * 60)
    print("FINAL MODEL EVALUATION")
    print("=" * 60)
    print(f"\nAccuracy: {results['accuracy']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])


if __name__ == "__main__":
    main()
