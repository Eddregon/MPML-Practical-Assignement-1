import numpy as np


def train_mock(RDD_Xy, iterations, learning_rate, lambda_reg):
    """
    Mock training function returning fixed weights and bias.
    """
    w = np.zeros(11)
    b = -1.0

    return w, b


def accuracy_mock(w, b, RDD_Xy):
    """
    Mock accuracy function using parallel map/reduce.
    """
    correct, n = RDD_Xy.map(
        lambda xy: (
            int(int(np.dot(w, xy[0]) + b >= 0) == xy[1]), 1
        )
    ).reduce(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    )

    return correct / n