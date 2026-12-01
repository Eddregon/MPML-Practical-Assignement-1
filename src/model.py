import numpy as np

def sigmoid(z):
    """
    Compute the sigmoid function.
    """
    return 1 / (1 + np.exp(-z))

def predict(w, b, X):
    """
    Predict the labels for the input features X using the weights w and bias b.
    """
    z = np.dot(w, X) + b
    y_hat = sigmoid(z)
    y_pred = 1 if y_hat >= 0.5 else 0
    return y_pred

def compute_gradient(xy, w, b):
    X, y = xy

    z = np.dot(w, X) + b
    y_hat = sigmoid(z)
    error = y_hat - y

    dw = error * X # Gradient w
    db = error # Gradient b

    # Loss function
    # version more stable
    # loss = np.logaddexp(0, (1 - 2 * y) * z)
    loss = -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    return (dw, db, 1, loss)


def train(RDD_Xy, iterations, learning_rate, lambda_reg):
    k = 11

    w = np.random.uniform(-1, 1, k)
    b = np.random.uniform(-1, 1)

    cost_history = []

    for it in range(iterations + 1):

        # Compute gradients and loss in a single MapReduce
        gradients = RDD_Xy.map(
            lambda xy: compute_gradient(xy, w, b)
        )

        dw_sum, db_sum, m, loss_sum = gradients.reduce(
            lambda a, b: (
                a[0] + b[0],
                a[1] + b[1],
                a[2] + b[2],
                a[3] + b[3]
            )
        )

        # Compute cost with L2 regularization
        cost = loss_sum / m + (lambda_reg / (2 * k)) * np.sum(w ** 2)

        # Display cost after each parameter update
        if it > 0:
            cost_history.append(cost)
            print(f"Iteration {it}/{iterations}: Cost = {cost:.6f}")

        if it == iterations:
            break

        # Compute final gradients
        dw = dw_sum / m + (lambda_reg / k) * w
        db = db_sum / m

        # Update parameters
        w -= learning_rate * dw
        b -= learning_rate * db

    train.cost_history = cost_history

    return w, b

def accuracy(w, b, RDD_Xy):
    """
    Compute the classification accuracy using parallel
    map/reduce operations.
    """

    correct, m = RDD_Xy.map(
        lambda xy: (int(predict(w, b, xy[0]) == xy[1]), 1)
    ).reduce(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    )

    return correct / m