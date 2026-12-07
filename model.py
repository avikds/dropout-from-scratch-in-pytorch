"""
Dropout from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - drop_units
import torch

def drop_units(h, p, generator=None):
    """
    Randomly zero entries of a tensor independently with probability p.

    An entry is kept when its sampled random value is >= p.
    Kept values remain unchanged; no rescaling is applied.

    Args:
        h (torch.Tensor): Input tensor of any shape.
        p (float): Probability of dropping each entry, in [0, 1].
        generator (torch.Generator, optional): Random number generator
            for reproducible sampling.

    Returns:
        torch.Tensor: Tensor with randomly dropped entries set to zero.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("Dropout probability p must be between 0 and 1.")

    # Generate an independent random value for every entry.
    random_values = torch.rand(
        h.shape,
        device=h.device,
        generator=generator
    )

    # Keep entries whose random values are greater than or equal to p.
    keep_mask = random_values >= p

    # Apply the mask without rescaling the surviving activations.
    return h * keep_mask

