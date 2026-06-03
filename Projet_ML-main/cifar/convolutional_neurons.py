import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from tensorflow.keras.datasets import cifar10

(x_train, y_train), _ = cifar10.load_data()

image = mpimg.imread("photo_chat.png")
# image = x_train[0]

K1 = np.ones((3, 3)) / 9

K2 = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])

K3 = np.array([
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1]
])

K4 = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
])

K5 = np.array([
    [-2, 0, 2],
    [-1, 0, 1],
    [-2, 0, 2]
])

K6 = np.array([
    [-1, 1, 1],
    [-2, -1, 0],
    [0, 1, 2]
])


def convolution2d_grayscale(image, kernel):
    """
    Convolution 2D simple avec padding zéro.
    image : matrice (H, W)
    kernel : matrice (3, 3)
    """

    if image.ndim == 3:
        image = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]

    H, W = image.shape
    K = kernel.shape[0]

    pad = K // 2

    # Padding de zéros autour de l'image pour filtrer les bords
    padded = np.zeros((H + 2 * pad, W + 2 * pad))
    padded[pad:pad + H, pad:pad + W] = image

    output = np.zeros((H, W))

    # Convolution
    for i in range(H):
        for j in range(W):
            region = padded[i:i + K, j:j + K]
            output[i, j] = np.sum(region * kernel)

    return output


def display_filters(image, colors="grayscale", save_path=None):
    if colors not in ["grayscale", "rgb"]:
        raise ValueError("colors doit être 'grayscale' ou 'rgb'")

    if colors == "grayscale":
        f1 = convolution2d_grayscale(image, K1)
        f2 = convolution2d_grayscale(image, K2)
        f3 = convolution2d_grayscale(image, K3)
        f4 = convolution2d_grayscale(image, K4)
        f5 = convolution2d_grayscale(image, K5)
        f6 = convolution2d_grayscale(image, K6)

        fig, axes = plt.subplots(2, 4, figsize=(12, 6))

        axes[0, 0].imshow(image, cmap='gray')
        axes[0, 0].set_title("Original")

        axes[0, 1].imshow(f1, cmap='gray')
        axes[0, 1].set_title("K1 (Blur)")

        axes[0, 2].imshow(f2, cmap='gray')
        axes[0, 2].set_title("K2")

        axes[0, 3].imshow(f3, cmap='gray')
        axes[0, 3].set_title("K3")

        axes[1, 0].imshow(f4, cmap='gray')
        axes[1, 0].set_title("K4")

        axes[1, 1].imshow(f5, cmap='gray')
        axes[1, 1].set_title("K5")

        axes[1, 2].imshow(f6, cmap='gray')
        axes[1, 2].set_title("K6")

        for ax in axes.ravel():
            ax.axis("off")

    elif colors == "rgb":
        f1 = convolution2d_rgb(image, K1, K1, K1)
        f2 = convolution2d_rgb(image, K2, K2, K2)
        f3 = convolution2d_rgb(image, K3, K3, K3)
        f4 = convolution2d_rgb(image, K4, K4, K4)
        f5 = convolution2d_rgb(image, K5, K5, K5)
        f6 = convolution2d_rgb(image, K6, K6, K6)

        fig, axes = plt.subplots(2, 4, figsize=(12, 6))

        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original")

        axes[0, 1].imshow(f1)
        axes[0, 1].set_title("K1 (Blur)")

        axes[0, 2].imshow(f2)
        axes[0, 2].set_title("K2")

        axes[0, 3].imshow(f3)
        axes[0, 3].set_title("K3")

        axes[1, 0].imshow(f4)
        axes[1, 0].set_title("K4")

        axes[1, 1].imshow(f5)
        axes[1, 1].set_title("K5")

        axes[1, 2].imshow(f6)
        axes[1, 2].set_title("K6")

        axes[1, 3].axis("off")

        for ax in axes.ravel():
            ax.axis("off")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


display_filters(image, save_path="resultats_grayscale.png")


def convolution2d_rgb(image, K_r, K_g, K_b):
    H, W, C = image.shape
    pad = 1

    output = np.zeros((H, W))

    kernels = [K_r, K_g, K_b]

    for c in range(3):
        channel = image[:, :, c]

        padded = np.zeros((H + 2 * pad, W + 2 * pad))
        padded[pad:pad + H, pad:pad + W] = channel

        for i in range(H):
            for j in range(W):
                region = padded[i:i + 3, j:j + 3]
                output[i, j] += np.sum(region * kernels[c])

    return output


display_filters(image, colors="rgb", save_path="resultats_rgb.png")
