import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# REGRESSION MODEL EXAMPLE
# ============================================================================

def build_regression_model(X, y, test_size=0.2, random_state=42):
    """
    Build and train a regression model.
    
    Parameters:
    - X: Features (DataFrame or array)
    - y: Target variable (Series or array)
    - test_size: Proportion of data for testing
    - random_state: For reproducibility
    
    Returns:
    - Dictionary with model, scaler, metrics, and predictions
    """
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=random_state)
    }
    
    results = {}
    
    for name, model in models.items():
        # Train
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Evaluate
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'mse': mse,
            'rmse': rmse,
            'r2_score': r2,
            'y_pred': y_pred,
            'y_test': y_test
        }
        
        print(f"\n{name} Results:")
        print(f"  MSE: {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R² Score: {r2:.4f}")
    
    return results, scaler


# ============================================================================
# CLASSIFICATION MODEL EXAMPLE
# ============================================================================

def build_classification_model(X, y, test_size=0.2, random_state=42):
    """
    Build and train a classification model.
    
    Parameters:
    - X: Features (DataFrame or array)
    - y: Target variable (Series or array)
    - test_size: Proportion of data for testing
    - random_state: For reproducibility
    
    Returns:
    - Dictionary with model, scaler, metrics, and predictions
    """
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'Logistic Regression': LogisticRegression(random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state)
    }
    
    results = {}
    
    for name, model in models.items():
        # Train
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'y_pred': y_pred,
            'y_test': y_test,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"\n{name} Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
    
    return results, scaler


# ============================================================================
# EXAMPLE USAGE WITH SYNTHETIC DATA
# ============================================================================

if __name__ == "__main__":
    
    # Example 1: Regression with Synthetic Data
    print("=" * 60)
    print("REGRESSION MODEL EXAMPLE")
    print("=" * 60)
    
    # Generate synthetic regression data
    np.random.seed(42)
    n_samples = 200
    X_reg = np.random.randn(n_samples, 3)
    y_reg = 2 * X_reg[:, 0] + 3 * X_reg[:, 1] - 1.5 * X_reg[:, 2] + np.random.randn(n_samples) * 0.5
    
    X_reg_df = pd.DataFrame(X_reg, columns=['feature_1', 'feature_2', 'feature_3'])
    
    reg_results, reg_scaler = build_regression_model(X_reg_df, y_reg)
    
    # Example 2: Classification with Synthetic Data
    print("\n" + "=" * 60)
    print("CLASSIFICATION MODEL EXAMPLE")
    print("=" * 60)
    
    # Generate synthetic classification data
    from sklearn.datasets import make_classification
    X_clf, y_clf = make_classification(
        n_samples=200, n_features=4, n_informative=3,
        n_redundant=0, random_state=42
    )
    
    X_clf_df = pd.DataFrame(X_clf, columns=['feature_1', 'feature_2', 'feature_3', 'feature_4'])
    
    clf_results, clf_scaler = build_classification_model(X_clf_df, y_clf)
    
    # Example 3: Using Real Dataset (Iris)
    print("\n" + "=" * 60)
    print("REAL DATASET EXAMPLE (IRIS)")
    print("=" * 60)
    
    from sklearn.datasets import load_iris
    
    iris = load_iris()
    X_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
    y_iris = iris.target
    
    print(f"\nDataset shape: {X_iris.shape}")
    print(f"Classes: {np.unique(y_iris)}")
    
    iris_results, iris_scaler = build_classification_model(X_iris, y_iris)
# task-2
