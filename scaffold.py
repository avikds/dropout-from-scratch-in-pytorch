"""
Dropout from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Dropout from Scratch in PyTorch (Hinton et al., 2012).

Story: check the paper's claims about the mean network on a net small enough to list all
2^N of its dropout networks; then run the paper's MNIST experiment at CPU size, a big
network on 2,000 training digits trained three ways (plain backpropagation, 50% hidden
dropout with the max-norm constraint, and 20% input dropout as well), counting errors on
the 10,000 test digits with the mean network; compare the mean network with averaging
sampled dropout networks; and see the constraint hold at a learning rate far too large.
Takes about a minute on a CPU.
"""
import os
import tempfile
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F


def load_mnist(n_train=2000, n_test=10000):
    """The first n_train MNIST training images and the first n_test test images, flattened to [0, 1]."""
    path = os.path.join(tempfile.gettempdir(), "dml_mnist.npz")
    if not os.path.exists(path):
        part = path + f".{os.getpid()}.part"
        urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", part)
        os.replace(part, path)
    with np.load(path) as d:
        x_tr, y_tr, x_te, y_te = d["x_train"][:n_train], d["y_train"][:n_train], d["x_test"][:n_test], d["y_test"][:n_test]
    images = lambda a: torch.tensor(a.reshape(len(a), -1), dtype=torch.float32) / 255.0
    labels = lambda a: torch.tensor(a.astype(np.int64))
    return images(x_tr), labels(y_tr), images(x_te), labels(y_te)


def main():
    X_train, y_train, X_test, y_test = load_mnist(2000, 10000)
    print(f"MNIST: {len(X_train)} training images, {len(X_test)} test images")

    # ---- 1. One hidden layer: the mean network against all 2^N dropout networks ----
    torch.manual_seed(0)
    small = DropoutMLP((784, 10, 10), p_input=0.0, p_hidden=0.5)
    train_dropout_net(small, X_train, y_train, epochs=5, eps0=2.0, f=0.98, T=2)
    x, y = X_test[:1000], y_test[:1000]
    with torch.no_grad():
        log_probs = F.log_softmax(subnet_outputs(small, x), dim=-1)
        geo = geometric_mean(log_probs)
        mean_probs = torch.softmax(mean_network(small)(x), dim=-1)
        mean_lp, subnet_lp = log_prob_gap(small, x, y)
    print(f"\n[1] a 784-10-10 net has {log_probs.shape[0]} dropout networks")
    print(f"    largest |geometric mean of all of them - mean network| over 1000 test digits: {float((geo - mean_probs).abs().max()):.1e}")
    print(f"    log p(correct class): mean network {float(mean_lp.mean()):.3f}, average dropout network {float(subnet_lp.mean()):.3f}; "
          f"mean network at least as high on {float((mean_lp >= subnet_lp - 1e-6).float().mean()):.0%} of the digits")

    # ---- 2. A big network on a small training set ----
    print("\n[2] 784-400-400-10 on 2000 training digits, 60 epochs (errors counted with the mean network)")
    results = overfitting_experiment(X_train, y_train, X_test, y_test)
    for name, r in results.items():
        print(f"    {name:<24} training errors {r['train_errors']:>4} / {len(X_train)}   test errors {r['test_errors']:>4} / {len(X_test)}")

    # ---- 3. The mean network against averaging sampled dropout networks ----
    model = results["hidden + input dropout"]["model"]
    print(f"\n[3] test errors of the hidden + input dropout net: mean network {count_errors(model, X_test, y_test)}")
    for n in (1, 10, 100):
        print(f"    average of {n:>3} sampled dropout networks: {sampled_average_errors(model, X_test, y_test, n_samples=n)}")

    # ---- 4. The constraint holds whatever the update ----
    print("\n[4] 3 epochs at a starting learning rate of 30, no dropout: largest squared length of a hidden unit's incoming weights")
    for l in (None, 15.0):
        torch.manual_seed(0)
        net = DropoutMLP((784, 400, 400, 10), p_input=0.0, p_hidden=0.0)
        train_dropout_net(net, X_train, y_train, epochs=3, eps0=30.0, f=0.98, T=2, l=l)
        biggest = max(float((layer.weight ** 2).sum(dim=1).max()) for layer in net.layers[:-1])
        print(f"    {'no constraint' if l is None else 'max-norm, l = 15':<17} {biggest:.3g}")


if __name__ == "__main__":
    main()

