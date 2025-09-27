import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import networkx as nx

def plot_length_vs_n(df, save_path='../notebooks/length_vs_n_scatter.png'):
    plt.figure(figsize=(12, 7))
    sns.scatterplot(data=df, x='start_number', y='sequence_length', hue='start_number_parity', palette='viridis', alpha=0.6)
    plt.title('Collatz Sequence Length vs. Starting Number')
    plt.xlabel('Starting Number (n)')
    plt.ylabel('Sequence Length')
    plt.xscale('log') # Log scale for better distribution visualization
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", c='0.7')
    plt.legend(title='Parity of n')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Scatter plot saved to {save_path}")

def plot_max_value_vs_n(df, save_path='../notebooks/max_value_vs_n_loglog.png'):
    plt.figure(figsize=(12, 7))
    sns.scatterplot(data=df, x='start_number', y='max_value', hue='start_number_parity', palette='magma', alpha=0.6)
    plt.title('Collatz Max Value vs. Starting Number (Log-Log Scale)')
    plt.xlabel('Starting Number (n)')
    plt.ylabel('Maximum Value in Sequence')
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", c='0.7')
    plt.legend(title='Parity of n')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Log-log plot saved to {save_path}")

def plot_collatz_tree(limit=100, save_path='../notebooks/collatz_tree.png'):
    G = nx.DiGraph()

    # Add nodes and edges based on the inverse Collatz function
    # For any number N, its predecessors are 2N, and if (N-1) is divisible by 3 and (N-1)/3 is odd, then (N-1)/3
    for n in range(1, limit + 1):
        G.add_node(n)
        # Even predecessor
        even_pred = 2 * n
        if even_pred <= limit * 2: # Extend limit to see more of the tree structure
            G.add_edge(even_pred, n)
        
        # Odd predecessor (if it exists and is an integer, and not 1)
        if (n - 1) % 3 == 0 and n > 1: # (n-1)/3 must be an integer
            odd_pred = (n - 1) // 3
            if odd_pred % 2 != 0: # and odd_pred must be odd
                if odd_pred <= limit * 2:
                    G.add_edge(odd_pred, n)
    
    # Filter nodes that are not part of any sequence leading to 1 within the limit
    # (e.g., if a node's predecessor is > limit, it might not be connected to the graph generated for <= limit)
    # For simplicity, we'll draw all nodes we generated up to a certain limit.
    
    # Draw the graph
    plt.figure(figsize=(15, 10))
    pos = nx.spring_layout(G, k=0.15, iterations=20) # You can experiment with different layouts
    nx.draw_networkx_nodes(G, pos, node_size=50, node_color="skyblue", alpha=0.8)
    nx.draw_networkx_edges(G, pos, edge_color="gray", alpha=0.5, arrowsize=10)
    nx.draw_networkx_labels(G, pos, font_size=8, font_color="black")
    
    plt.title(f'Collatz Tree for n <= {limit}')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Collatz tree diagram saved to {save_path}")

if __name__ == "__main__":
    # Example usage (assuming data_analysis.py has load_and_clean_data)
    from data_analysis import load_and_clean_data
    df = load_and_clean_data()
    df['start_number_parity'] = df['start_number'].apply(lambda x: 'Even' if x % 2 == 0 else 'Odd')
    
    plot_length_vs_n(df)
    plot_max_value_vs_n(df)
    plot_collatz_tree(limit=100)
