import pandas as pd
import numpy as np

def load_and_clean_data(file_path='../data/collatz_data.csv'):
    df = pd.read_csv(file_path)
    # The 'full_path' column is stored as a string representation of a list.
    # We need to convert it back to a list for further processing if needed.
    # For now, we will drop it as it is optional and can be memory intensive.
    if 'full_path' in df.columns:
        df = df.drop(columns=['full_path'])
    
    # Check for missing values
    if df.isnull().sum().sum() > 0:
        print("Warning: Missing values found in the dataset.")
        # Depending on the analysis, we might want to fill or drop them.
        # For now, we'll just report.

    return df

def perform_statistical_analysis(df):
    print("\n--- Statistical Summary ---")
    print("\nSequence Length:")
    print(df['sequence_length'].describe())
    print("\nMax Value:")
    print(df['max_value'].describe())
    print("\nOdd Steps:")
    print(df['odd_steps'].describe())

    print("\n--- Correlations ---")
    correlation_matrix = df[['start_number', 'sequence_length', 'max_value', 'odd_steps']].corr()
    print(correlation_matrix)
    return correlation_matrix

if __name__ == "__main__":
    df = load_and_clean_data()
    print("Data loaded successfully. Head of the DataFrame:")
    print(df.head())
    perform_statistical_analysis(df)
