import numpy as np


class Persistence:
    def predict(self, context, horizon):
        last = np.asarray(context, dtype=np.float32)[:, -1]
        return np.array([0.5]), np.repeat(last[:, None, None], horizon, axis=1)
