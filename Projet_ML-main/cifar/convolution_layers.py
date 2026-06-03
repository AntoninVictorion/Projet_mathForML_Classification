import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from tensorflow.keras.datasets import cifar10


def convolution(image, kernels, biases, padding=1):
    """
    image : (H, W, 3)
    kernels : (64, 3, 3, 3)
    biases : (64,)

    return : (H, W, 64)
    """

    H, W, C = image.shape
    num_filters = kernels.shape[0]

    # Padding (pour garder 32x32)
    padded = np.pad(image, ((padding, padding), (padding, padding), (0, 0)))

    # Output
    output = np.zeros((H, W, num_filters))

    # Convolution
    for f in range(num_filters):  # pour chaque filtre
        K = kernels[f]
        b = biases[f]

        for i in range(H):
            for j in range(W):
                # Extraction du patch 3x3x3
                patch = padded[i:i + 3, j:j + 3, :]

                # Produit + somme
                output[i, j, f] = np.sum(patch * K) + b

    return output


def max_pooling(image, size=2, stride=2):
    H, W, C = image.shape

    out_H = H // size
    out_W = W // size

    output = np.zeros((out_H, out_W, C))

    for f in range(C):
        for i in range(out_H):
            for j in range(out_W):
                patch = image[
                    i * stride:i * stride + size,
                    j * stride:j * stride + size,
                    f
                ]

                output[i, j, f] = np.max(patch)

    return output


def relu(x):
    return np.maximum(0, x)


def flatten(x):
    return x.reshape(-1)


def dense(x, W, b):
    return np.dot(W, x) + b


def softmax(x):
    e_x = np.exp(x - np.max(x))  # stabilité numérique
    return e_x / np.sum(e_x)


if __name__ == "__main__":
    (x_train, y_train), _ = cifar10.load_data()

    # image CIFAR-10 (exemple)
    image = x_train[0]

    print(f"Dimension initiale : {image.shape}")

    # Layer 1 : convolution par 64 filtres (32, 32, 64)
    kernels_1 = np.random.randn(64, 3, 3, 3) * 0.01
    biases_1 = np.zeros(64)

    conv_1 = relu(convolution(image, kernels_1, biases_1))
    print(f"Dimension après L1 (Convolution 2D) : {conv_1.shape}")  # (32, 32, 64)

    # Layer 2 : convolution par 64 filtres 3D (32, 32, 64)
    kernels_2 = np.random.randn(64, 3, 3, 64) * 0.01
    biases_2 = np.zeros(64)

    conv_2 = relu(convolution(conv_1, kernels_2, biases_2))
    print(f"Dimension après L2 (Convolution 3D) :{conv_2.shape}")  # (32, 32, 64)

    # Layer 3 : Max-Pooling (16, 16, 64)
    pooled_1 = max_pooling(conv_2)
    print(f"Dimension après L3 (Max-Pooling) : {pooled_1.shape}")  # (16, 16, 64)

    # Layer 4 : convolution par 64 filtres 3D (16, 16, 64)
    kernels_4 = np.random.randn(64, 3, 3, 64) * 0.01
    biases_4 = np.zeros(64)

    conv_4 = relu(convolution(pooled_1, kernels_4, biases_4))
    print(f"Dimension après L4 (Convolution 3D) :{conv_4.shape}")  # (16, 16, 64)

    # Layer 5 : Max-Pooling (8, 8, 64)
    pooled_2 = max_pooling(conv_4)
    print(f"Dimension après L5 (Max-Pooling) : {pooled_2.shape}")  # (8, 8, 64)

    # Layer 6 : convolution par 64 filtres 3D (8, 8, 64)
    kernels_6 = np.random.randn(64, 3, 3, 64) * 0.01
    biases_5 = np.zeros(64)

    conv_6 = relu(convolution(pooled_2, kernels_6, biases_5))
    print(f"Dimension après L6 (Convolution 3D) :{conv_6.shape}")  # (8, 8, 64)

    # Layer 7 : aplatissement
    flat = flatten(conv_6)
    print(f"Dimension après L7 (Flatten) :{flat.shape}")  # (4096,)

    # Layer 8 : densification
    W_dense = np.random.randn(10, 4096) * 0.01
    b_dense = np.random.randn(10) * 0.01

    # Logits
    logits = dense(flat, W_dense, b_dense)
    print(f"Dimension du logits : {logits.shape}")  # (10,)

    # Softmax
    probs = softmax(logits)
    print(f"Dimension de la probabilités : {probs.shape}")  # (10,)
    print(f"Somme = {np.sum(probs)}")  # ≈ 1
