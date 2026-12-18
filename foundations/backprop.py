import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        
        pred = x @ w + b
        pred = 1.0 / (1.0 + np.exp(-pred))

        L = 0.5 * np.square(y_true - pred)
        
        g_w = (pred - y_true) * pred * (1 - pred) * x
        g_b = (pred - y_true) * pred * (1 - pred)

        return (np.round(g_w, 5), np.round(g_b, 5))
