from tensorflow.keras.datasets import cifar10
import mnist.models as mnist
import numpy as np

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

print(f"Dimension de x_train : {x_train.shape}")
print(f"Dimension de y_train : {y_train.shape}")
print(f"Dimension de x_test : {x_test.shape}")
print(f"Dimension de y_test : {y_test.shape}")

# Flatten labels
y_train = y_train.flatten()
y_test = y_test.flatten()

# Normalisation
x_train = x_train.astype(np.float32) / 255.0
x_test = x_test.astype(np.float32) / 255.0

# Conversion en niveau de gris
x_train_gray = 0.299 * x_train[:, :, :, 0] + 0.587 * x_train[:, :, :, 1] + 0.114 * x_train[:, :, :, 2]
x_test_gray = 0.299 * x_test[:, :, :, 0] + 0.587 * x_test[:, :, :, 1] + 0.114 * x_test[:, :, :, 2]

print('\n' + 20 * '=', "Normalisation et conversion en niveau de gris", 20 * '=',
      f"\nDimension de x_train : {x_train_gray.shape}"
      f"\nDimension de x_test : {x_test_gray.shape}"
      f"\nClasses : {np.unique(y_train)}")

# Aplatir les données
x_train_gray = x_train_gray.reshape(50000, 1024)  # 32*32 = 1024
x_test_gray = x_test_gray.reshape(10000, 1024)

x_train = x_train.reshape(50000, 3072)  # 32*32*3 = 3072
x_test = x_test.reshape(10000, 3072)

# Entrainement avec le modèle linéaire de MNIST
print('\n' + 20 * '=', "Comparison with linear model", 20 * '=',
      '\n' + 10 * '—', "Gray training", 10 * '—')
A_gray, b_gray, losses_gray = mnist.train_linear_model(x_train_gray, y_train, epochs=100, lr=0.1)

print(10 * '—', "Color training", 10 * '—')
A, b, losses = mnist.train_linear_model(x_train, y_train, epochs=100, lr=0.1)

# Test d'accuracy avec le modèle linéaire de MNIST
linear_acc_gray = mnist.accuracy_linear(x_test_gray, y_test, A_gray, b_gray)
linear_acc = mnist.accuracy_linear(x_test, y_test, A, b)
print(f"Accuracy test (gray) : {linear_acc_gray}"
      f"\nAccuracy test (RGB) : {linear_acc:.4f}")

if linear_acc_gray > linear_acc:
    print("Accuracy gray > Accuracy RGB")
else:
    print("Accuracy RGB > Accuracy gray")

# Entrainement avec le modèle à couches cachées de MNIST
print('\n' + 20 * '=', "Comparison with model with hidden layers", 20 * '=',
      '\n' + 10 * '—', "Gray training", 10 * '—')
params_gray, losses_gray = mnist.train_mlp(
    x_train_gray,
    y_train,
    hidden_layers=[128, 64],
    epochs=100,
    lr=0.1,
)

print(10 * '—', "Colored training", 10 * '—')
params, losses = mnist.train_mlp(
    x_train,
    y_train,
    hidden_layers=[128, 64],
    epochs=100,
    lr=0.1,
)

# Test d'accuracy avec le modèle à couches cachées de MNIST
mpl_acc_gray = mnist.accuracy_mlp(x_test_gray, y_test, params_gray, hidden_layers=[128, 64])
mpl_acc = mnist.accuracy_mlp(x_test, y_test, params, hidden_layers=[128, 64])

print(f"Accuracy test (gray) : {mpl_acc_gray}"
      f"\nAccuracy test (RGB) : {mpl_acc:.4f}")

if mpl_acc_gray > mpl_acc:
    print("Accuracy gray > Accuracy RGB")
else:
    print("Accuracy RGB > Accuracy gray")
