import numpy as np
from pyspark import SparkContext


def readFile(filename):
    """
    Read the CSV and return an RDD of (X, y) tuples.
    """
    sc = SparkContext.getOrCreate()

    rdd = sc.textFile(filename)

    rdd_parsed = rdd.map(lambda line: line.split(','))

    rdd_Xy = rdd_parsed.map(
        lambda x: (np.array(x[:-1], dtype=float), int(x[-1]))
    )

    return rdd_Xy


def normalize(RDD_Xy):
    """
    Standardize the 11 features using parallel map/reduce
    operations, leaving labels unchanged.
    """
    X_sum, X_sum_squares, n = RDD_Xy.map(
        lambda xy: (xy[0], xy[0] ** 2, 1)
    ).reduce(
        lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2])
    )

    mu = X_sum / n
    variance = X_sum_squares / n - mu ** 2
    sigma = np.sqrt(np.maximum(variance, 0))

    sigma_safe = np.where(sigma == 0, 1, sigma)

    RDD_normalized = RDD_Xy.map(
        lambda xy: ((xy[0] - mu) / sigma_safe, xy[1])
    )

    return RDD_normalized