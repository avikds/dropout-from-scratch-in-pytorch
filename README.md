# Dropout from Scratch in PyTorch

Improving neural networks by preventing co-adaptation of feature detectors (Hinton, Srivastava, Krizhevsky, Sutskever and Salakhutdinov, 2012), rebuilt in PyTorch. Write the paper's dropout, which omits each hidden unit with probability 0.5 and each input pixel with probability 0.2 on every training case, and its mean network, which keeps every unit at test time and halves the outgoing weights instead. Check the paper's claims about the mean network by enumerating all 2^N dropout networks of a small net: it equals their normalized geometric mean, and it gives the correct answer a higher log probability than they do on average. Then train the way the paper does, with a max-norm constraint on each hidden unit's incoming weights, a learning rate that decays every epoch and a momentum that rises, and reproduce a small version of its MNIST result: a big network trained on 2,000 digits overfits, hidden dropout cuts the test errors, and input dropout cuts them again.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** drop_units
- [x] **2.** DropoutMLP
- [x] **3.** mean_network
- [x] **4.** subnet_outputs
- [x] **5.** geometric_mean
- [x] **6.** log_prob_gap
- [x] **7.** max_norm_
- [x] **8.** paper_schedule
- [x] **9.** momentum_step_
- [x] **10.** train_dropout_net
- [x] **11.** count_errors
- [x] **12.** sampled_average_errors
- [x] **13.** overfitting_experiment

## Results

```
MNIST: 2000 training images, 10000 test images

[1] a 784-10-10 net has 1024 dropout networks
    largest |geometric mean of all of them - mean network| over 1000 test digits: 3.3e-07
    log p(correct class): mean network -1.797, average dropout network -2.185; mean network at least as high on 100% of the digits

[2] 784-400-400-10 on 2000 training digits, 60 epochs (errors counted with the mean network)
    standard                 training errors    0 / 2000   test errors  874 / 10000
    hidden dropout           training errors    0 / 2000   test errors  727 / 10000
    hidden + input dropout   training errors    0 / 2000   test errors  652 / 10000

[3] test errors of the hidden + input dropout net: mean network 652
    average of   1 sampled dropout networks: 955
    average of  10 sampled dropout networks: 679
    average of 100 sampled dropout networks: 650

[4] 3 epochs at a starting learning rate of 30, no dropout: largest squared length of a hidden unit's incoming weights
    no constraint     3.96e+17
    max-norm, l = 15  15
```
