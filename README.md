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

---

Built on Deep-ML.
