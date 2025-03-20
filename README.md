# Titanic Survival Prediction

Machine learning project that predicts passenger survival on the Titanic using historical data.

## Project Overview

This project uses the classic Titanic dataset to predict which passengers survived the disaster. It implements multiple machine learning algorithms and compares their performance.

## Dataset

The Titanic dataset contains information about passengers including:
- Pclass (Passenger Class)
- Sex
- Age
- SibSp (Siblings/Spouses Aboard)
- Parch (Parents/Children Aboard)
- Fare
- Embarked (Port of Embarkation)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Train the model:
```bash
python main.py
```

2. Make predictions:
```bash
python predict.py
```

## Model Performance

- Logistic Regression: 81.01% accuracy
- Random Forest: 83.24% accuracy
- Gradient Boosting: 83.24% accuracy

## Project Structure

```
titanic_survival/
├── data_loader.py           # Data loading functions
├── data_preprocessing.py    # Data cleaning and feature engineering
├── eda.py                   # Exploratory data analysis
├── model_training.py        # Model training and evaluation
├── main.py                  # Main pipeline script
├── predict.py                # Prediction script
├── model.pkl               # Trained model
├── scaler.pkl              # Feature scaler
├── train.csv               # Training data
├── test.csv                # Test data
└── requirements.txt        # Python dependencies
```

## Features

- Data preprocessing with missing value handling
- Feature engineering (FamilySize, Title extraction)
- Multiple model comparison
- Cross-validation
- Model evaluation metrics

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
