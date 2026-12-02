import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(0, 50)
lr_decay = [0.001, 0.1, 0.5, 0.99]

fig, ax = plt.subplots(nrows=1, ncols=4, figsize=(15, 4))
plt_ind = np.arange(4) + 141

for decay, ind in zip(lr_decay, plt_ind):
    plt.subplot(ind)
    learn_rate = np.exp(-epochs * decay)
    plt.plot(epochs, learn_rate, c="cyan")
    plt.title("decay rate: " + str(decay))
    plt.xlabel("epochs $t$")
    plt.ylabel(r"$\eta^{(t)}$")

fig.subplots_adjust(hspace=0.5, wspace=0.35)
plt.savefig("delta_learning_rate.png", dpi=150, bbox_inches="tight")
plt.show()
