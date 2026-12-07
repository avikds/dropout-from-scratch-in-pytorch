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

# Step 3 - mean_network
import copy


def mean_network(model):
    """
    Create the paper's test-time mean network from a trained DropoutMLP.

    A deep copy is created so that the original model remains unchanged.
    Each layer's weights are multiplied by the keep probability of the
    units feeding into that layer.

    The first layer uses the input keep probability (1 - p_input).
    All subsequent layers use the hidden-unit keep probability
    (1 - p_hidden).

    Biases remain unchanged, and the resulting network is placed
    in evaluation mode.

    Args:
        model (DropoutMLP): Trained neural network with dropout.

    Returns:
        DropoutMLP: Deep-copied mean network in evaluation mode.
    """

    # Create a deep copy to preserve the original model.
    mean_model = copy.deepcopy(model)

    # Scale each layer's weights according to the keep probability
    # of the units providing its inputs.
    with torch.no_grad():
        for i, layer in enumerate(mean_model.layers):

            if i == 0:
                keep_probability = 1.0 - model.p_input
            else:
                keep_probability = 1.0 - model.p_hidden

            layer.weight.mul_(keep_probability)

    # Disable dropout by switching the copied model to evaluation mode.
    mean_model.eval()

    return mean_model

# Step 4 - subnet_outputs
def subnet_outputs(model, x):
    """
    Enumerate the outputs of all possible dropout subnetworks
    of a one-hidden-layer DropoutMLP.

    Each subnetwork is represented by an integer s in the range
    [0, 2**N - 1]. Hidden unit j is kept when bit j of s is 1.

    Inputs are always retained. Only hidden units are dropped,
    and no rescaling is applied.

    Args:
        model (DropoutMLP): Network with exactly one hidden layer.
        x (torch.Tensor): Input batch of shape (B, d).

    Returns:
        torch.Tensor: Stacked outputs of shape (2**N, B, k),
                      ordered by subnetwork integer s.
    """

    # Compute hidden activations once using the first layer and ReLU.
    h = torch.relu(model.layers[0](x))

    # Determine the number of hidden units.
    N = h.shape[1]

    # Store the outputs of all possible dropout subnetworks.
    outputs = []

    # Enumerate all 2**N possible hidden-unit configurations.
    for s in range(2**N):

        # Construct a binary mask for the current subnetwork.
        # Hidden unit j is retained when bit j of s is 1.
        mask = torch.tensor(
            [(s >> j) & 1 for j in range(N)],
            dtype=h.dtype,
            device=h.device
        )

        # Apply the mask without rescaling the remaining activations.
        masked_h = h * mask

        # Compute the output of the current subnetwork.
        output = model.layers[1](masked_h)

        # Store the output.
        outputs.append(output)

    # Stack all subnetwork outputs along a new first dimension.
    return torch.stack(outputs, dim=0)

# Step 5 - geometric_mean
def geometric_mean(log_probs):
    """
    Compute the normalized geometric mean of multiple predicted
    probability distributions.

    The geometric mean is calculated in log space by averaging
    the log probabilities across models, followed by softmax
    normalization across the class dimension.

    Args:
        log_probs (torch.Tensor): Log probabilities with shape
            (M, B, k), where:
                M = number of models,
                B = number of examples,
                k = number of classes.

    Returns:
        torch.Tensor: Normalized geometric mean probabilities
            with shape (B, k). Each row sums to 1.
    """

    # Average log probabilities across all models.
    mean_log_probs = log_probs.mean(dim=0)

    # Normalize the geometric mean using softmax over classes.
    return torch.softmax(mean_log_probs, dim=-1)

# Step 6 - log_prob_gap
import torch.nn.functional as F


def log_prob_gap(model, x, y):
    """
    Compare the correct-class log probabilities of the mean network
    and all possible dropout subnetworks.

    Args:
        model (DropoutMLP): One-hidden-layer dropout network.
        x (torch.Tensor): Input batch of shape (B, d).
        y (torch.Tensor): Ground-truth class labels of shape (B,).

    Returns:
        tuple:
            mean_log_prob (torch.Tensor): Correct-class log probabilities
                from the mean network, shape (B,).
            avg_subnet_log_prob (torch.Tensor): Average correct-class
                log probabilities across all dropout networks, shape (B,).
    """

    # Evaluate the mean network with all hidden units present.
    mean_model = mean_network(model)
    mean_logits = mean_model(x)

    # Calculate log probabilities and select the correct class.
    mean_log_probs = F.log_softmax(mean_logits, dim=-1)
    y = y.to(device=mean_logits.device, dtype=torch.long).reshape(-1)

    mean_correct_log_prob = mean_log_probs.gather(
        dim=1,
        index=y.unsqueeze(1)
    ).squeeze(1)

    # Enumerate the outputs of all possible dropout subnetworks.
    all_logits = subnet_outputs(model, x)

    # Calculate log probabilities for every subnetwork.
    all_log_probs = F.log_softmax(all_logits, dim=-1)

    # Expand the target labels to match the subnetwork dimension.
    expanded_y = y.view(1, -1, 1).expand(
        all_log_probs.shape[0], -1, 1
    )

    # Extract the correct-class log probability from each subnetwork.
    subnet_correct_log_probs = all_log_probs.gather(
        dim=2,
        index=expanded_y
    ).squeeze(2)

    # Average the correct-class log probabilities across all subnetworks.
    avg_subnet_log_prob = subnet_correct_log_probs.mean(dim=0)

    return mean_correct_log_prob, avg_subnet_log_prob


def squared_error_gap(model, x, target):
    """
    Compare the squared errors of the mean network and all possible
    dropout subnetworks.

    The squared errors are summed over output units for each example.
    The errors of individual dropout subnetworks are then averaged.

    Args:
        model (DropoutMLP): One-hidden-layer dropout network.
        x (torch.Tensor): Input batch of shape (B, d).
        target (torch.Tensor): Regression targets of shape (B, k).

    Returns:
        tuple:
            mean_squared_error (torch.Tensor): Squared error of the
                mean network, shape (B,).
            avg_subnet_squared_error (torch.Tensor): Average squared
                error across all dropout subnetworks, shape (B,).
    """

    # Obtain predictions from the mean network.
    mean_model = mean_network(model)
    mean_prediction = mean_model(x)

    # Calculate squared error, summed over output units.
    mean_squared_error = (
        (mean_prediction - target) ** 2
    ).sum(dim=-1)

    # Enumerate predictions from all dropout subnetworks.
    all_predictions = subnet_outputs(model, x)

    # Calculate squared error for every subnetwork and example.
    subnet_squared_errors = (
        (all_predictions - target.unsqueeze(0)) ** 2
    ).sum(dim=-1)

    # Average squared errors across all dropout subnetworks.
    avg_subnet_squared_error = subnet_squared_errors.mean(dim=0)

    return mean_squared_error, avg_subnet_squared_error

# Step 7 - max_norm_
def max_norm_(model, l=15.0):
    """
    Apply the max-norm constraint to the incoming weights of every
    hidden unit, excluding the final output layer.

    Each row of a hidden layer's weight matrix represents the
    incoming weight vector of one hidden unit.

    If a row's squared L2 norm exceeds l, scale that row so that
    its squared norm becomes exactly l, preserving its direction.

    The operation modifies the model's weights in place without
    recording the changes for automatic differentiation.

    Args:
        model (DropoutMLP): Neural network whose weights are constrained.
        l (float): Maximum allowed squared L2 norm for each hidden
            unit's incoming weight vector. Defaults to 15.0.

    Returns:
        DropoutMLP: The same model with constrained hidden-layer weights.
    """

    # Disable gradient tracking during the in-place weight updates.
    with torch.no_grad():

        # Apply max-norm only to hidden layers, excluding the output layer.
        for layer in model.layers[:-1]:

            # Calculate the squared L2 norm of each incoming weight row.
            squared_norms = layer.weight.pow(2).sum(dim=1)

            # Find rows whose squared norm exceeds the specified bound.
            over_limit = squared_norms > l

            # Scale only the rows that exceed the maximum norm.
            if over_limit.any():

                # Calculate the factor required to reduce each selected
                # row's squared norm to exactly l.
                scale = torch.sqrt(
                    l / squared_norms[over_limit]
                )

                # Explicitly assign the scaled rows back to the original
                # weight matrix. Advanced indexing otherwise returns a copy.
                layer.weight[over_limit] = (
                    layer.weight[over_limit] * scale.unsqueeze(1)
                )

    return model

# Step 8 - paper_schedule
def paper_schedule(epoch, eps0=10.0, f=0.998, p_i=0.5, p_f=0.99, T=500):
    """
    Calculate the learning rate and momentum for a given training epoch.

    The learning rate decays exponentially after every epoch, while
    momentum increases linearly from p_i to p_f over the first T epochs.

    After epoch T, momentum remains fixed at p_f.

    Args:
        epoch (int): Current training epoch, starting from 0.
        eps0 (float): Initial learning rate. Defaults to 10.0.
        f (float): Learning-rate decay factor. Defaults to 0.998.
        p_i (float): Initial momentum. Defaults to 0.5.
        p_f (float): Final momentum. Defaults to 0.99.
        T (int): Number of epochs over which momentum increases.
            Defaults to 500.

    Returns:
        tuple[float, float]: Learning rate and momentum for the
            specified epoch.
    """

    # Calculate the exponentially decaying learning rate.
    lr = eps0 * (f ** epoch)

    # Increase momentum linearly during the first T epochs.
    if epoch < T:
        momentum = (
            (1.0 - epoch / T) * p_i
            + (epoch / T) * p_f
        )
    else:
        # Keep momentum fixed at its final value after epoch T.
        momentum = p_f

    return float(lr), float(momentum)

# Step 9 - momentum_step_
def momentum_step_(params, velocities, lr, momentum):
    """
    Perform one in-place update using the paper's momentum method.

    The velocity is updated using the previous velocity and the
    current minibatch gradient. The parameter is then updated
    by adding the new velocity.

    Args:
        params (list): Model parameter tensors with computed gradients.
        velocities (list): Previous update tensors, matching the
            shapes of the corresponding parameters.
        lr (float): Current learning rate.
        momentum (float): Current momentum coefficient.

    Returns:
        None
    """

    # Parameter and velocity updates should not be tracked by autograd.
    with torch.no_grad():

        for w, v in zip(params, velocities):

            # Update the velocity using momentum and the minibatch gradient.
            v.mul_(momentum).add_(
                w.grad,
                alpha=-(1.0 - momentum) * lr
            )

            # Update the parameter using the new velocity.
            w.add_(v)

# Step 10 - train_dropout_net
def train_dropout_net(
    model,
    X,
    y,
    epochs,
    eps0=10.0,
    f=0.998,
    T=500,
    l=15.0,
    batch_size=100,
    seed=0
):
    """
    Train a DropoutMLP using the original paper's training procedure.

    The training procedure uses:
        - Input and hidden-unit dropout.
        - Minibatch stochastic gradient descent.
        - An exponentially decaying learning rate.
        - Linearly increasing momentum.
        - The paper's custom momentum update.
        - A max-norm constraint on hidden-layer weights.

    Args:
        model (DropoutMLP): Neural network to train.
        X (torch.Tensor): Training inputs of shape (N, d).
        y (torch.Tensor): Training labels of shape (N,).
        epochs (int): Number of training epochs.
        eps0 (float): Initial learning rate. Defaults to 10.0.
        f (float): Learning-rate decay factor. Defaults to 0.998.
        T (int): Number of epochs for the momentum schedule.
            Defaults to 500.
        l (float or None): Maximum squared L2 norm for hidden-layer
            weight rows. Set to None to disable the constraint.
        batch_size (int): Number of examples per minibatch.
            Defaults to 100.
        seed (int): Random seed for reproducible shuffling and dropout.
            Defaults to 0.

    Returns:
        list[float]: Average training loss for each epoch.
    """

    # Create a seeded generator for reproducible shuffling and dropout.
    g = torch.Generator().manual_seed(seed)

    # Collect all model parameters.
    params = list(model.parameters())

    # Initialize one velocity tensor for each parameter.
    velocities = [torch.zeros_like(p) for p in params]

    # Store the average training loss of each epoch.
    epoch_losses = []

    # Iterate through the training epochs.
    for epoch in range(epochs):

        # Obtain the learning rate and momentum for the current epoch.
        lr, momentum = paper_schedule(
            epoch, eps0, f, 0.5, 0.99, T
        )

        # Enable dropout by placing the model in training mode.
        model.train()

        # Randomly shuffle the training examples using the same generator.
        order = torch.randperm(len(X), generator=g)

        # Accumulate the total loss for this epoch.
        total_loss = 0.0

        # Iterate through the shuffled data in minibatches.
        for start in range(0, len(X), batch_size):

            # Select the indices for the current minibatch.
            idx = order[start:start + batch_size]

            # Compute the minibatch loss using dropout.
            loss = F.cross_entropy(
                model(X[idx], generator=g),
                y[idx]
            )

            # Clear gradients from the previous minibatch.
            model.zero_grad()

            # Compute gradients using backpropagation.
            loss.backward()

            # Update parameters and velocities using the paper's
            # momentum-based optimization method.
            momentum_step_(
                params,
                velocities,
                lr,
                momentum
            )

            # Apply the max-norm constraint when enabled.
            if l is not None:
                max_norm_(model, l)

            # Accumulate the loss weighted by the minibatch size.
            total_loss += loss.item() * len(idx)

        # Calculate the average loss over all training examples.
        average_loss = total_loss / len(X)

        # Record the epoch's average training loss.
        epoch_losses.append(average_loss)

    return epoch_losses

# Step 11 - count_errors
def count_errors(model, X, y):
    """
    Count the number of incorrectly classified examples using
    the mean network of a trained DropoutMLP.

    The mean network is evaluated without gradient computation.
    The original model remains unchanged, including its training mode.

    Args:
        model (DropoutMLP): Trained neural network.
        X (torch.Tensor): Input examples of shape (B, d).
        y (torch.Tensor): Ground-truth class labels of shape (B,).

    Returns:
        int: Number of incorrectly classified examples.
    """

    # Create the test-time mean network without modifying the original.
    mean_model = mean_network(model)

    # Perform inference without tracking gradients.
    with torch.no_grad():

        # Obtain logits from the mean network.
        logits = mean_model(X)

        # Select the class with the highest logit for each example.
        predictions = logits.argmax(dim=1)

        # Ensure target labels have the correct shape and device.
        targets = y.reshape(-1).to(logits.device)

        # Count the number of incorrect predictions.
        errors = (predictions != targets).sum().item()

    return int(errors)

# Step 12 - sampled_average_errors
def sampled_average_errors(model, X, y, n_samples=100, seed=0):
    """
    Count classification errors using the average predictions
    of multiple randomly sampled dropout networks.

    Each forward pass samples a new dropout configuration.
    The softmax probabilities from all sampled networks are
    averaged before making the final predictions.

    The model's original training/evaluation mode is restored
    after inference.

    Args:
        model (DropoutMLP): Trained neural network.
        X (torch.Tensor): Input examples of shape (B, d).
        y (torch.Tensor): Ground-truth class labels of shape (B,).
        n_samples (int): Number of dropout networks to sample.
            Defaults to 100.
        seed (int): Random seed for reproducible sampling.
            Defaults to 0.

    Returns:
        int: Number of incorrectly classified examples.
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")

    # Create a seeded generator for reproducible dropout sampling.
    g = torch.Generator().manual_seed(seed)

    # Save the model's original training/evaluation mode.
    original_mode = model.training

    try:
        # Enable dropout so every forward pass samples new masks.
        model.train()

        # Accumulate predicted probabilities without computing gradients.
        with torch.no_grad():

            probability_sum = None

            # Sample multiple dropout networks and average their predictions.
            for _ in range(n_samples):

                # Forward pass through a randomly sampled dropout network.
                logits = model(X, generator=g)

                # Convert logits into class probabilities.
                probabilities = F.softmax(logits, dim=1)

                # Accumulate the probabilities from each sampled network.
                if probability_sum is None:
                    probability_sum = probabilities.clone()
                else:
                    probability_sum += probabilities

            # Calculate the average class probabilities.
            average_probabilities = probability_sum / n_samples

            # Select the class with the highest average probability.
            predictions = average_probabilities.argmax(dim=1)

            # Ensure target labels match the prediction device and shape.
            targets = y.reshape(-1).to(average_probabilities.device)

            # Count incorrectly classified examples.
            errors = (predictions != targets).sum().item()

    finally:
        # Restore the model's original training/evaluation mode.
        model.train(original_mode)

    return int(errors)

# Step 13 - overfitting_experiment
def overfitting_experiment(
    X_train,
    y_train,
    X_test,
    y_test,
    hidden=400,
    epochs=60,
    eps0=2.0,
    f=0.98,
    seed=0
):
    """
    Reproduce a small version of the original dropout paper's
    MNIST overfitting experiment.

    Three neural networks with identical architectures are trained:

    1. standard:
       No input dropout, no hidden dropout, and no max-norm constraint.

    2. hidden dropout:
       Hidden-unit dropout with probability 0.5 and a max-norm
       constraint of 15.0.

    3. hidden + input dropout:
       Input dropout with probability 0.2, hidden-unit dropout
       with probability 0.5, and a max-norm constraint of 15.0.

    All networks use the same training data, learning-rate schedule,
    momentum schedule, and random seed.

    Args:
        X_train (torch.Tensor): Training inputs of shape (N, 784).
        y_train (torch.Tensor): Training labels of shape (N,).
        X_test (torch.Tensor): Test inputs of shape (M, 784).
        y_test (torch.Tensor): Test labels of shape (M,).
        hidden (int): Number of units in each hidden layer.
            Defaults to 400.
        epochs (int): Number of training epochs. Defaults to 60.
        eps0 (float): Initial learning rate. Defaults to 2.0.
        f (float): Learning-rate decay factor. Defaults to 0.98.
        seed (int): Random seed for reproducibility. Defaults to 0.

    Returns:
        dict: Results for the three experiments, where each entry
        contains training errors, test errors, and the trained model.
    """

    # Define the three dropout configurations and their constraints.
    configurations = [
        ("standard", 0.0, 0.0, None),
        ("hidden dropout", 0.0, 0.5, 15.0),
        ("hidden + input dropout", 0.2, 0.5, 15.0),
    ]

    # Calculate the number of epochs for the momentum schedule.
    T = max(epochs // 3, 1)

    # Store the results of all three experiments.
    results = {}

    # Train each network using the same architecture and random seed.
    for name, p_input, p_hidden, max_norm in configurations:

        # Reset the random seed so all networks start with
        # identical weight initialization.
        torch.manual_seed(seed)

        # Build the fully connected network.
        model = DropoutMLP(
            sizes=(784, hidden, hidden, 10),
            p_input=p_input,
            p_hidden=p_hidden
        )

        # Train the network using the paper's training procedure.
        train_dropout_net(
            model,
            X_train,
            y_train,
            epochs,
            eps0=eps0,
            f=f,
            T=T,
            l=max_norm,
            seed=seed
        )

        # Evaluate classification errors using the mean network.
        train_errors = count_errors(
            model,
            X_train,
            y_train
        )

        test_errors = count_errors(
            model,
            X_test,
            y_test
        )

        # Save the errors and trained model for this configuration.
        results[name] = {
            "train_errors": train_errors,
            "test_errors": test_errors,
            "model": model
        }

    return results

