import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

def feature_engineering(df):
    df['log_start_number'] = np.log(df['start_number'])
    df['is_even'] = (df['start_number'] % 2 == 0).astype(int)
    df['bit_count'] = df['start_number'].apply(lambda x: bin(x).count('1'))
    
    # Example of a simple 'mod value' feature - can be expanded
    df['mod3'] = df['start_number'] % 3
    
    # More advanced features like 'parity history' would require re-generating sequences
    # or storing them in the initial data collection, which we currently drop.
    # For this phase, we'll stick to features derivable directly from 'start_number'.

    return df

def target_selection(df):
    X = df[['log_start_number', 'is_even', 'bit_count', 'mod3']]
    y_length = df['sequence_length']
    y_max_value = np.log(df['max_value']) # Log scale for max_value
    
    return X, y_length, y_max_value

def train_evaluate_model(X, y, model, model_name):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n--- {model_name} Performance ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2 Score: {r2:.4f}")
    
    return model, rmse, r2

def plot_feature_importance(model, feature_names, save_path='../notebooks/feature_importance.png'):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        plt.title("Feature Importance")
        plt.bar(range(len(indices)), importances[indices], align="center")
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=90)
        plt.xlim([-1, len(indices)])
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Feature importance plot saved to {save_path}")
    else:
        print("Model does not have feature_importances_ attribute.")

if __name__ == "__main__":
    from data_analysis import load_and_clean_data
    df = load_and_clean_data()
    df = feature_engineering(df)
    X, y_length, y_max_value = target_selection(df)

    # Linear Regression for Sequence Length
    lr_model_length = LinearRegression()
    print("\n--- Predicting Sequence Length with Linear Regression ---")
    lr_model_length, _, _ = train_evaluate_model(X, y_length, lr_model_length, "Linear Regression (Length)")

    # Random Forest for Sequence Length
    rf_model_length = RandomForestRegressor(n_estimators=100, random_state=42)
    print("\n--- Predicting Sequence Length with Random Forest ---")
    rf_model_length, _, _ = train_evaluate_model(X, y_length, rf_model_length, "Random Forest (Length)")
    plot_feature_importance(rf_model_length, X.columns, save_path='../notebooks/rf_feature_importance_length.png')

    # Linear Regression for Max Value
    lr_model_max_value = LinearRegression()
    print("\n--- Predicting Max Value with Linear Regression ---")
    lr_model_max_value, _, _ = train_evaluate_model(X, y_max_value, lr_model_max_value, "Linear Regression (Max Value)")

    # Random Forest for Max Value
    rf_model_max_value = RandomForestRegressor(n_estimators=100, random_state=42)
    print("\n--- Predicting Max Value with Random Forest ---")
    rf_model_max_value, _, _ = train_evaluate_model(X, y_max_value, rf_model_max_value, "Random Forest (Max Value)")
    plot_feature_importance(rf_model_max_value, X.columns, save_path='../notebooks/rf_feature_importance_max_value.png')
