# Linear Regression - Loan Repayment Prediction

A machine learning project that implements linear regression in two different ways to predict loan repayment probability.

## Project Overview

This project compares two approaches to linear regression:
1. **Matrix Method** (`matrix_method.py`) - Manual implementation using NumPy linear algebra
2. **Scikit-learn Method** (`sklearn_method.py`) - Using the scikit-learn library

Both methods train on historical loan data and predict repayment probability for new borrowers.

## Features

- Predicts loan repayment probability based on:
  - Age
  - Income (LPA)
  - Loan Amount (LPA)
  - Credit Score
  - Loan Tenure (Months)
  - Existing Loans Count

## Getting Started

### Prerequisites
- Python 3.7+

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd linear-regression
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Matrix Method (NumPy):
```bash
python matrix_method.py
```

### Run Scikit-learn Method:
```bash
python sklearn_method.py
```

## Data Files

- `data.csv` - Historical training data with features and target variable
- `new_data.csv` - New loan applications for prediction

## Output

- Model coefficients (intercept and feature weights)
- Predictions for new data
- Optionally, saved model (`sklearn_model.pkl`)
