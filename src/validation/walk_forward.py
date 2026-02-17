# validation/walk_forward.py

import numpy as np
import matplotlib.pyplot as plt

import numpy as np



class WalkForwardSplitter:
    def __init__(self, train_window, test_window, purge_gap=0):
        self.train_window = train_window
        self.test_window = test_window
        self.purge_gap = purge_gap

    def split(self, timestamps):
        n_samples = len(timestamps)
        splits = []

        start = 0

        while True:
            train_start = start
            train_end = train_start + self.train_window

            test_start = train_end + self.purge_gap
            test_end = test_start + self.test_window

            if test_end > n_samples:
                break

            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_end)  # ← THIS LINE MATTERS

            splits.append((train_idx, test_idx))

            start += self.test_window
        
        


        return splits





timestamps = list(range(200))
splitter = WalkForwardSplitter(100, 20, purge_gap=5)          # fixed windows with a purge gap of 5 and step size of 20
splits = splitter.split(timestamps)

for i, (train, test) in enumerate(splits):
    plt.scatter(train, [i] * len(train), s=2)
    plt.scatter(test, [i] * len(test), s=2)

plt.xlabel("Time index")
plt.ylabel("Split number")
plt.title("Walk-forward splits")
plt.show()
