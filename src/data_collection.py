import pandas as pd
from collatz_solver import generate_sequence

def collect_collatz_data(limit=10**5):
    data = []
    for n in range(1, limit + 1):
        sequence = generate_sequence(n)
        sequence_length = len(sequence)
        max_value = max(sequence)
        odd_steps = sum(1 for x in sequence if x % 2 != 0 and x != 1) # Don't count 1 as an odd step here.
        data.append({
            'start_number': n,
            'sequence_length': sequence_length,
            'max_value': max_value,
            'odd_steps': odd_steps,
            'full_path': sequence # Optional, but good for analysis
        })
    return pd.DataFrame(data)

if __name__ == "__main__":
    print("Collecting Collatz data...")
    df = collect_collatz_data()
    df.to_csv('../data/collatz_data.csv', index=False)
    print("Data collection complete. Saved to data/collatz_data.csv")
