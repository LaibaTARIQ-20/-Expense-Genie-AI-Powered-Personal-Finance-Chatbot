# pipeline/transaction_classification.py
import pandas as pd

def classify_transaction(row):
    """
    Instead of ML prediction, just return the category from the dataset.
    """
    if 'category' not in row or pd.isna(row['category']):
        return "Uncategorized"
    return row['category']
