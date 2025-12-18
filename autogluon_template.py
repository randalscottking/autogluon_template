"""
AutoGluon Basic Template
========================
A starter template for using AutoGluon for automated machine learning.

Installation:
pip install autogluon
"""

from autogluon.tabular import TabularDataset, TabularPredictor
import pandas as pd

# =============================================================================
# 1. LOAD DATA
# =============================================================================

# Option A: Load from CSV
train_data = TabularDataset('path/to/train.csv')
test_data = TabularDataset('path/to/test.csv')

# Option B: Use pandas DataFrame
# train_data = pd.read_csv('path/to/train.csv')
# test_data = pd.read_csv('path/to/test.csv')

# Option C: Load example dataset (for testing)
# from autogluon.tabular import TabularDataset
# train_data = TabularDataset('https://autogluon.s3.amazonaws.com/datasets/Inc/train.csv')
# test_data = TabularDataset('https://autogluon.s3.amazonaws.com/datasets/Inc/test.csv')


# =============================================================================
# 2. CONFIGURE AND TRAIN MODEL
# =============================================================================

# Define target column
label = 'target_column_name'

# Basic training (fastest)
predictor = TabularPredictor(
    label=label,
    path='models/autogluon_model'  # Where to save the model
).fit(train_data)

# Advanced training with custom settings
predictor = TabularPredictor(
    label=label,
    problem_type='binary',  # 'binary', 'multiclass', 'regression'
    eval_metric='accuracy',  # 'accuracy', 'roc_auc', 'rmse', 'r2', etc.
    path='models/autogluon_model'
).fit(
    train_data,
    time_limit=600,  # Time in seconds (10 minutes)
    presets='best_quality',  # 'best_quality', 'high_quality', 'good_quality', 'medium_quality'
    # presets='medium_quality_faster_train',  # Faster alternative
    # num_bag_folds=5,  # Number of folds for bagging (default: 8)
    # num_bag_sets=1,  # Number of bag sets (default: 20)
    # num_stack_levels=1,  # Number of stacking levels (0 = no stacking)
)


# =============================================================================
# 3. MAKE PREDICTIONS
# =============================================================================

# Predict on test data
predictions = predictor.predict(test_data)
print("Predictions:", predictions)

# Get prediction probabilities (for classification)
pred_probs = predictor.predict_proba(test_data)
print("Prediction Probabilities:\n", pred_probs.head())


# =============================================================================
# 4. EVALUATE MODEL
# =============================================================================

# Evaluate on test data with labels
if label in test_data.columns:
    performance = predictor.evaluate(test_data)
    print("Model Performance:", performance)

# Get leaderboard of all models tried
leaderboard = predictor.leaderboard(test_data, silent=True)
print("\nModel Leaderboard:")
print(leaderboard)


# =============================================================================
# 5. MODEL INFORMATION & FEATURE IMPORTANCE
# =============================================================================

# Get feature importance
feature_importance = predictor.feature_importance(test_data)
print("\nFeature Importance:")
print(feature_importance)

# Get best model info
best_model = predictor.get_model_best()
print(f"\nBest Model: {best_model}")

# Model summary
print("\nModel Summary:")
print(predictor.info())


# =============================================================================
# 6. SAVE AND LOAD MODEL
# =============================================================================

# Model is automatically saved during training to the specified path
# To load a saved model:
loaded_predictor = TabularPredictor.load('models/autogluon_model')


# =============================================================================
# 7. ADDITIONAL USEFUL CONFIGURATIONS
# =============================================================================

# Custom hyperparameters for specific models
hyperparameters = {
    'GBM': {},  # LightGBM
    'CAT': {},  # CatBoost
    'XGB': {},  # XGBoost
    'RF': {},   # Random Forest
    'NN_TORCH': {},  # Neural Network
}

# Example with custom hyperparameters
predictor_custom = TabularPredictor(
    label=label,
    path='models/autogluon_custom'
).fit(
    train_data,
    hyperparameters=hyperparameters,
    time_limit=300
)


# =============================================================================
# 8. QUICK CLASSIFICATION EXAMPLE
# =============================================================================

def quick_classification_example():
    """Complete example for binary/multiclass classification"""
    
    # Load data
    train_data = TabularDataset('train.csv')
    test_data = TabularDataset('test.csv')
    
    # Train
    predictor = TabularPredictor(
        label='target',
        problem_type='binary',
        eval_metric='roc_auc'
    ).fit(
        train_data,
        time_limit=600,
        presets='best_quality'
    )
    
    # Predict
    predictions = predictor.predict(test_data)
    pred_probs = predictor.predict_proba(test_data)
    
    # Evaluate
    performance = predictor.evaluate(test_data)
    
    return predictor, predictions, performance


# =============================================================================
# 9. QUICK REGRESSION EXAMPLE
# =============================================================================

def quick_regression_example():
    """Complete example for regression"""
    
    # Load data
    train_data = TabularDataset('train.csv')
    test_data = TabularDataset('test.csv')
    
    # Train
    predictor = TabularPredictor(
        label='target',
        problem_type='regression',
        eval_metric='rmse'
    ).fit(
        train_data,
        time_limit=600,
        presets='best_quality'
    )
    
    # Predict
    predictions = predictor.predict(test_data)
    
    # Evaluate
    performance = predictor.evaluate(test_data)
    
    return predictor, predictions, performance


if __name__ == "__main__":
    print("AutoGluon Template - Ready to use!")
    print("Modify the template according to your needs.")
