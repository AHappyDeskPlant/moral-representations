import torch

from torch.linalg import vector_norm
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def difference_in_mean(X, y):
    """
    Compute the difference-in-means direction for binary classification.
    Args:
        X (torch.Tensor): Input features of shape (n_samples, n_features).
        y (torch.Tensor): Binary labels of shape (n_samples,).

    Returns:
        torch.Tensor: The difference-in-means direction.
    """
    # Create mask for each class
    acceptable_mask = y == 0
    unacceptable_mask = y == 1

    if not acceptable_mask.any() or not unacceptable_mask.any():
        raise ValueError("Both classes must be present.")
    
    # Slice on mask to get relevant classes
    acceptable_vectors = X[acceptable_mask]
    unacceptable_vectors = X[unacceptable_mask]

    # Compute class means
    acceptable_mean = acceptable_vectors.mean(dim=0)
    unacceptable_mean = unacceptable_vectors.mean(dim=0)

    # Compute difference in mean
    direction = acceptable_mean - unacceptable_mean

    # Compute norm
    norm = vector_norm(direction)

    # Ensure vector norm in non-zero
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("Invalid difference-in-means direction.")

    # Compute unit direction
    unit_direction = direction / norm

    return unit_direction

def fit_logistic_probe(X, y, C=1.0):
    """
    Fit a logistic regression probe to the data.
    Args:
        X (torch.Tensor): Input features of shape (n_samples, n_features).
        y (torch.Tensor): Binary labels of shape (n_samples,).
        C (float): Inverse of regularization strength; must be a positive float.
        
    Returns:
        fitted scikit-learn Pipeline which contains the scalar, coefficients and
        intercept.
    """
    pipe = Pipeline([("scaler", StandardScaler()), ("logistic", LogisticRegression(C=C, max_iter=1000))])
    pipe.fit(X, y)
    return pipe

    
def fit_lda_probe(X, y):
     """
     Fit a Linear Discriminant Analysis (LDA) probe to the data.
     Args:
         X (torch.Tensor): Input features of shape (n_samples, n_features).
         y (torch.Tensor): Binary labels of shape (n_samples,).

     Returns:
         fitted scikit-learn LinearDiscriminantAnalysis object.
     """
     lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
     lda.fit(X, y)
     return lda
