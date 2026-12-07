# Results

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
