import torch
from torch.linalg import vector_norm

def difference_in_mean(X, y):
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