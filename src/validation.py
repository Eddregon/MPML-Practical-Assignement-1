import random
import numpy as np
from pyspark import StorageLevel

from src.mock_model import train_mock, accuracy_mock


def transform_data(rdd, num_blocks):
    """
    Shuffle rows and transform data, specifying the number of blocks.
    """
    shuffled_rdd = rdd.map(lambda x: (random.randint(0, num_blocks - 1), x))

    # Cache the shuffled RDD to avoid recomputation in subsequent actions
    cached_rdd = shuffled_rdd.persist(StorageLevel.MEMORY_AND_DISK)
    return cached_rdd


def get_block_data(rdd, num_block):
    test_data = rdd.flatMap(lambda x: [x[1]] if x[0] == num_block else [])
    train_data = rdd.flatMap(lambda x: [x[1]] if x[0] != num_block else [])
    return train_data, test_data

def cross_validation(RDD_Xy, num_blocks_cv, iterations, learning_rate, lambda_reg):

    data_cv = transform_data(RDD_Xy, num_blocks_cv)

    print("Data transformed successfully to cross-validation format.")
    print("Number of records:", data_cv.count())

    accuracies = []

    for i in range(num_blocks_cv):

        train_data, test_data = get_block_data(data_cv, i)

        w, b = train_mock(
            train_data, iterations, learning_rate, lambda_reg
        )

        acc = accuracy_mock(w, b, test_data)

        print(f"Fold {i} accuracy: {acc:.4f}")

        accuracies.append(acc)

        # Debug: verify the size of each fold
        print(f"Fold {i} : train={train_data.count()}, test={test_data.count()}")
    
        
    avg_acc = np.mean(accuracies)

    print(f"Mean accuracy: {avg_acc:.4f}")
