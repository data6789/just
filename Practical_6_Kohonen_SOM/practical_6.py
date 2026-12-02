import matplotlib.pyplot as plt
import numpy as np

m = 10
n = 10
n_x = 3000

rand = np.random.RandomState(0)
train_data = rand.randint(0, 255, (n_x, 3))
SOM = rand.randint(0, 255, (m, n, 3)).astype(float)

fig, ax = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(12, 3.5),
    subplot_kw=dict(xticks=[], yticks=[]),
)

ax[0].imshow(train_data.reshape(50, 60, 3))
ax[0].title.set_text("Training Data")

ax[1].imshow(SOM.astype(int))
ax[1].title.set_text("Randomly Initialized SOM Grid")

plt.tight_layout()
plt.savefig("kohonen_som_grid.png", dpi=150, bbox_inches="tight")
plt.show()
