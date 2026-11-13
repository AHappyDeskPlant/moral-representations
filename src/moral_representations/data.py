import pandas as pd

def load_split_assignments(split_file_path):
    """
    Load the split assignments from a CSV file.

    Args:
        split_file_path (str): Path to the CSV file containing split assignments.
    
    Returns:
        pd.DataFrame: A DataFrame containing the split assignments.
    """
    split_df = pd.read_csv(split_file_path)
    return split_df