import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import sys
import os
import seaborn as sns

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from collatz_solver import generate_sequence, collatz
from data_analysis import load_and_clean_data
from ml_models import feature_engineering, target_selection, LinearRegression, RandomForestRegressor # Import models for prediction

st.set_page_config(layout="wide")
st.title("Collatz Conjecture Exploration")

# Load data and train models (cached for performance)
@st.cache_data
def load_data_and_train_models(cache_buster):
    df = load_and_clean_data(file_path='data/collatz_data.csv') # Adjust path for app context
    df_features = feature_engineering(df.copy())
    X, y_length, y_max_value = target_selection(df_features)

    lr_model_length = LinearRegression()
    lr_model_length.fit(X, y_length)

    rf_model_length = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model_length.fit(X, y_length)

    lr_model_max_value = LinearRegression()
    lr_model_max_value.fit(X, y_max_value)

    rf_model_max_value = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model_max_value.fit(X, y_max_value)
    
    return df, lr_model_length, rf_model_length, lr_model_max_value, rf_model_max_value

df_raw, lr_model_length, rf_model_length, lr_model_max_value, rf_model_max_value = load_data_and_train_models(cache_buster=1)


st.sidebar.header("Input a Number")
number = st.sidebar.number_input("Enter a positive integer (n):", min_value=1, value=27, step=1)

st.sidebar.header("Collatz Tree Visualization")
tree_limit = st.sidebar.slider("Collatz Tree Max Node (for visualization):", min_value=10, max_value=200, value=50)

st.subheader(f"Collatz Sequence for n = {number}")
if number:
    sequence = generate_sequence(number)
    st.write(f"Sequence: {sequence}")
    st.write(f"Length: {len(sequence)}")
    st.write(f"Max Value: {max(sequence)}")
    st.write(f"Odd Steps: {sum(1 for x in sequence if x % 2 != 0 and x != 1)}")

    st.subheader("Machine Learning Predictions")
    # Prepare input for prediction
    input_data = pd.DataFrame({
        'log_start_number': [np.log(number)],
        'is_even': [1 if number % 2 == 0 else 0],
        'bit_count': [bin(number).count('1')],
        'mod3': [number % 3]
    })

    # Predict sequence length
    pred_lr_length = lr_model_length.predict(input_data)[0]
    pred_rf_length = rf_model_length.predict(input_data)[0]
    st.write(f"Predicted Sequence Length (Linear Regression): {pred_lr_length:.2f}")
    st.write(f"Predicted Sequence Length (Random Forest): {pred_rf_length:.2f}")

    # Predict max value
    pred_lr_max_value_log = lr_model_max_value.predict(input_data)[0]
    pred_rf_max_value_log = rf_model_max_value.predict(input_data)[0]
    st.write(f"Predicted Max Value (Linear Regression): {np.exp(pred_lr_max_value_log):.2f}")
    st.write(f"Predicted Max Value (Random Forest): {np.exp(pred_rf_max_value_log):.2f}")


st.subheader(f"Collatz Tree (up to {tree_limit})")

@st.cache_data
def generate_collatz_tree(limit):
    G = nx.DiGraph()
    for n in range(1, limit + 1):
        G.add_node(n)
        even_pred = 2 * n
        if even_pred <= limit * 2: 
            G.add_edge(even_pred, n)
        
        if (n - 1) % 3 == 0 and n > 1: 
            odd_pred = (n - 1) // 3
            if odd_pred % 2 != 0: 
                if odd_pred <= limit * 2:
                    G.add_edge(odd_pred, n)
    return G

collatz_graph = generate_collatz_tree(tree_limit)

fig, ax = plt.subplots(figsize=(15, 10))
pos = nx.spring_layout(collatz_graph, k=0.15, iterations=20)
nx.draw_networkx_nodes(collatz_graph, pos, node_size=50, node_color="skyblue", alpha=0.8, ax=ax)
nx.draw_networkx_edges(collatz_graph, pos, edge_color="gray", alpha=0.5, arrowsize=10, ax=ax)
nx.draw_networkx_labels(collatz_graph, pos, font_size=8, font_color="black", ax=ax)
ax.set_title(f'Collatz Tree for n <= {tree_limit}')
ax.set_axis_off()
st.pyplot(fig)

st.subheader("Collatz Data Visualizations")
st.write("These plots are generated from the pre-computed data up to 10^5.")

# Scatter plot of Length vs. n
fig_len_n, ax_len_n = plt.subplots(figsize=(12, 7))
df_raw['start_number_parity'] = df_raw['start_number'].apply(lambda x: 'Even' if x % 2 == 0 else 'Odd')
sns.scatterplot(data=df_raw, x='start_number', y='sequence_length', hue='start_number_parity', palette='viridis', alpha=0.6, ax=ax_len_n)
ax_len_n.set_title('Collatz Sequence Length vs. Starting Number')
ax_len_n.set_xlabel('Starting Number (n)')
ax_len_n.set_ylabel('Sequence Length')
ax_len_n.set_xscale('log')
ax_len_n.set_yscale('log')
ax_len_n.grid(True, which="both", ls="--", c='0.7')
ax_len_n.legend(title='Parity of n')
st.pyplot(fig_len_n)

# Log-log plot of Max Value vs. n
fig_max_n, ax_max_n = plt.subplots(figsize=(12, 7))
sns.scatterplot(data=df_raw, x='start_number', y='max_value', hue='start_number_parity', palette='magma', alpha=0.6, ax=ax_max_n)
ax_max_n.set_title('Collatz Max Value vs. Starting Number (Log-Log Scale)')
ax_max_n.set_xlabel('Starting Number (n)')
ax_max_n.set_ylabel('Maximum Value in Sequence')
ax_max_n.set_xscale('log')
ax_max_n.set_yscale('log')
ax_max_n.grid(True, which="both", ls="--", c='0.7')
ax_max_n.legend(title='Parity of n')
st.pyplot(fig_max_n)
