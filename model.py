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

# Step 2 - DropoutMLP
import torch.nn as nn


class DropoutMLP(nn.Module):
    """
    Fully connected multilayer perceptron with dropout applied to
    the input layer and every hidden layer.

    Input dropout probability: 0.2
    Hidden dropout probability: 0.5
    """

    def __init__(self, sizes=(784, 800, 800, 10), p_input=0.2, p_hidden=0.5):
        super().__init__()

        # Store network architecture and dropout probabilities.
        self.sizes = tuple(sizes)
        self.p_input = p_input
        self.p_hidden = p_hidden

        # Create a fully connected layer for each pair of adjacent sizes.
        self.layers = nn.ModuleList([
            nn.Linear(sizes[i], sizes[i + 1])
            for i in range(len(sizes) - 1)
        ])

        # Initialize weights with a normal distribution and biases with zeros.
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, x, generator=None):
        """
        Perform a forward pass through the network.

        Dropout is applied before each layer during training.
        Input dropout is used before the first layer, while hidden
        dropout is used before all subsequent layers.

        No dropout or weight scaling is applied during evaluation.

        Args:
            x (torch.Tensor): Input tensor of shape (B, sizes[0]).
            generator (torch.Generator, optional): Random number generator
                passed to the dropout function.

        Returns:
            torch.Tensor: Output logits of shape (B, sizes[-1]).
        """

        for i, layer in enumerate(self.layers):

            # Apply the appropriate dropout before each layer during training.
            if self.training:
                p = self.p_input if i == 0 else self.p_hidden
                x = drop_units(x, p, generator=generator)

            # Apply the fully connected layer.
            x = layer(x)

            # Apply ReLU after every layer except the output layer.
            if i < len(self.layers) - 1:
                x = torch.relu(x)

        return x

