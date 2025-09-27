# Collatz Conjecture Exploration Project

This project explores the fascinating Collatz Conjecture through data generation, visualization, and machine learning. The Collatz Conjecture states that for any positive integer `n`, repeatedly applying the function:

`f(n) = n / 2` (if n is even)
`f(n) = 3n + 1` (if n is odd)

will eventually lead to the number 1.

## Project Structure

```
collatz_project/
│── data/
│   └── collatz_data.csv
│── notebooks/
│   └── exploration.ipynb
│── src/
│   ├── collatz_solver.py
│   ├── data_analysis.py
│   ├── visualization.py
│   ├── ml_models.py
│── app/
│   └── streamlit_app.py
│── README.md
│── requirements.txt
```

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd collatz_project
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    venv\Scripts\activate   # On Windows
    source venv/bin/activate # On macOS/Linux
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Data Generation

To generate the Collatz data (up to 10^5 by default), run:

```bash
python src/data_collection.py
```
This will create `data/collatz_data.csv`.

### 2. Data Analysis and Visualizations

To perform statistical analysis and generate plots, run:

```bash
python src/data_analysis.py
python src/visualization.py
```
Plots will be saved in the `notebooks/` directory.

### 3. Machine Learning Models

To train and evaluate the machine learning models (Linear Regression and Random Forest), run:

```bash
python src/ml_models.py
```
Performance metrics will be printed, and feature importance plots will be saved in `notebooks/`.

### 4. Interactive Streamlit App

To run the interactive web application:

```bash
streamlit run app/streamlit_app.py
```

This app allows you to:

*   Input a number and see its Collatz sequence, length, max value, and odd steps.
*   View machine learning predictions for sequence length and max value.
*   Explore an interactive Collatz tree visualization.
*   See static visualizations generated from the full dataset.

## Deliverables

*   `collatz_data.csv`: Dataset of Collatz sequence metrics.
*   Jupyter notebooks (`.ipynb`): For exploration and detailed analysis (currently, static plots are generated directly).
*   Visualizations: 
    *   Collatz Tree: ![Collatz Tree](notebooks/collatz_tree.png)
    *   Sequence Length vs. Starting Number: ![Sequence Length vs. N](notebooks/length_vs_n_scatter.png)
    *   Max Value vs. Starting Number: ![Max Value vs. N](notebooks/max_value_vs_n_loglog.png)
*   Machine Learning Models: Trained models for sequence length and max value prediction, along with feature importance analysis.
*   Interactive Web App: A Streamlit application for real-time exploration.
*   Project Report: This `README.md` serves as a summary report.
