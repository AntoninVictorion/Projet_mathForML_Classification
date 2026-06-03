from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os


# ══════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT ET PRÉPARATION DES DONNÉES
# ══════════════════════════════════════════════════════════════════════════════

(x_train, y_train), (x_test, y_test) = mnist.load_data()

plt.imshow(x_train[1], cmap='gray')
plt.title("Label: " + str(y_train[1]))
# plt.show()

# Reshape pour avoir des vecteurs xi dans R^784
print(f"Dimension initiale de x_train : {x_train.shape}")
x_train = x_train.reshape(60000, 784)
print(f"Dimension initiale de x_test : {x_test.shape}")
x_test = x_test.reshape(10000, 784)
print(f"Dimension initiale de y_train : {y_train.shape}"
      f"\nDimension initiale de y_test : {y_test.shape}")

# Pixel compris entre 0 et 255, les ramener à [0, 1]
x_train = x_train / 255.0
x_test = x_test / 255.0

# Appliquer le one hot encoding
# Pour que les sorties soient de la forme [0,0,0,1,0,0,0,0,0,0] (pour un 3).
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

print("\n" + 10 * '—', "Redimension dans R^784", 10 * '—',
      f"\nDimension de x_train dans R^784 : {x_train.shape}"
      f"\nDimension de x_test dans R^784 : {x_test.shape}")

print(f"Dimension de y_train : {y_train.shape}"
      f"\nDimension de y_test : {y_test.shape}")

print('\n' + 10 * '—', "Normalisation entre 0 et 1", 10 * '—',
      f"\nmin(x_train) = {x_train.min()}\n"
      f"max(x_train) = {x_train.max()}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Fonctions utilitaires
# ══════════════════════════════════════════════════════════════════════════════

def softmax(o):
    o = o - np.max(o, axis=1, keepdims=True)
    exp_o = np.exp(o)
    return exp_o / np.sum(exp_o, axis=1, keepdims=True)


def relu(z):
    return np.maximum(0, z)


def relu_deriv(z):
    return (z > 0).astype(float)


def cross_entropy_loss(probs, y_onehot):
    n = y_onehot.shape[0]
    eps = 1e-15
    correct_probs = probs[np.arange(n), np.argmax(y_onehot, axis=1)]
    correct_probs = np.clip(correct_probs, eps, 1.0)
    return -np.mean(np.log(correct_probs))


# ══════════════════════════════════════════════════════════════════════════════
# 3. MODÈLE LINÉAIRE  o = Ax + b  (sans couche cachée)
# ══════════════════════════════════════════════════════════════════════════════

"""
    Le modèle est du type o = Ax + b
    A est une matrice de taille 10 * 784
    x est un vecteur colonne de taille 784 * 1
    b est un vecteur de taille 10 * 1
    o est un vecteur de taille 10 * 1
    On est donc en : (10, 784) * (784, 1) + (10, 1) = (10, 1)

    Or x_train est de taille (54000 * 784) donc le calcul devient impossible
    Donc on fait :
    o = x_train @ A.T + b
    (54000, 784) * (784, 10) + (10, 1) = (54000, 10)
"""

A = np.random.randn(10, 784) * 0.1
b = np.zeros(10)
print(f"\nDimension de A : {A.shape}")
print(f"Dimension de b : {b.shape}")

o = x_train @ A.T + b
print(f"Dimension de o : {o.shape}\n")

# Calcul du softmax
o_stable = o - np.max(o, axis=1, keepdims=True)
exp_o = np.exp(o_stable)
probs = exp_o / np.sum(exp_o, axis=1, keepdims=True)
print(10 * '—', f"Vérification qu'on retombe sur (60000, 10)", 10 * '—',
      f"\nDimension de probs : {probs.shape}")
print(f"Somme des colonnes pour chaque image : {np.sum(probs, axis=1)}")

y_pred = np.argmax(probs, axis=1)
print(f"\nPrédiction finale (numéro correspondant pour chaque image) : {y_pred}")

n = y_train.shape[0]
print(f"\nNombre d'exemples : {n}"
      f"\nDimension de y_train : {y_train.shape}"
      f"\nType de y_train : {y_train.dtype}")

correct_pred = probs[np.arange(n), np.argmax(y_train, axis=1)]
epsilon = 1e-15
correct_pred = np.clip(correct_pred, epsilon, 1.0)
loss = -np.mean(np.log(correct_pred))

print(f"\nLoss : {round(loss, 5)}"
      f"\nLoss de référence (pour 10 classes) : -log(1/10) ≈ {round(-np.log(1/10), 5)}")

if loss > -np.log(1/10):
    print("Modèle moins performant que du pur hasard !")
else:
    print("Modèle plus performant que du pur hasard !")

# ── Descente de gradient ──────────────────────────────────────────────────────

A = np.random.randn(10, 784) * 0.1
b = np.zeros(10)
pas_apprentissage = 0.1
n = x_train.shape[0]

Y = np.zeros((n, 10))
Y[np.arange(n), np.argmax(y_train, axis=1)] = 1

losses_lin = []
errors_lin = []

print("\n" + 20 * '═', " MODÈLE LINÉAIRE ", 20 * '═')

for epoch in range(300):

    # Forward pass
    o = x_train @ A.T + b
    probs = softmax(o)

    # Log-loss (cross-entropy)
    epsilon = 1e-15
    correct_probs = probs[np.arange(n), np.argmax(y_train, axis=1)]
    correct_probs = np.clip(correct_probs, epsilon, 1.0)
    loss = -np.mean(np.log(correct_probs))
    losses_lin.append(loss)
    errors_lin.append(np.mean(np.argmax(probs, axis=1) != np.argmax(y_train, axis=1)))

    # Calcul du gradient
    error = probs - Y
    dA = error.T @ x_train / n
    db = np.mean(error, axis=0)

    # Update des paramètres
    A -= pas_apprentissage * dA
    b -= pas_apprentissage * db

    if epoch % 50 == 0:
        print(f"Epoch {epoch} - Loss: {loss:.4f}")

    if epoch == 299:
        print(f"Epoch {epoch} - Loss finale: {loss:.4f}")


def predict_linear(x, A, b):
    return np.argmax(softmax(x @ A.T + b), axis=1)


err_train_lin = np.mean(predict_linear(x_train, A, b) != np.argmax(y_train, axis=1))
err_test_lin = np.mean(predict_linear(x_test, A, b) != np.argmax(y_test, axis=1))
print(f"\nTaux d'erreur Linéaire — Train : {err_train_lin*100:.2f}%  |  Test : {err_test_lin*100:.2f}%")


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODÈLE H=1  (1 couche cachée : 784 → 128 → 10)
# ══════════════════════════════════════════════════════════════════════════════

p1 = 128
lr = 0.1

A1 = np.random.randn(p1, 784) * np.sqrt(2 / 784)
b1 = np.zeros(p1)
A2 = np.random.randn(10, p1) * np.sqrt(2 / p1)
b2 = np.zeros(10)

losses_h1 = []
errors_h1 = []

print("\n" + 20 * '═', "MODÈLE H = 1 (p1 = 128)", 20 * '═')

for epoch in range(300):

    # Forward pass
    o1 = x_train @ A1.T + b1
    z1 = relu(o1)

    o2 = z1 @ A2.T + b2
    probs = softmax(o2)

    loss = cross_entropy_loss(probs, y_train)
    losses_h1.append(loss)
    errors_h1.append(np.mean(np.argmax(probs, axis=1) != np.argmax(y_train, axis=1)))

    # Backward pass
    dO2 = (probs - Y) / n
    dA2 = dO2.T @ z1
    db2 = dO2.sum(axis=0)
    dZ1 = dO2 @ A2

    dO1 = dZ1 * relu_deriv(o1)
    dA1 = dO1.T @ x_train
    db1 = dO1.sum(axis=0)

    A2 -= lr * dA2
    b2 -= lr * db2

    A1 -= lr * dA1
    b1 -= lr * db1

    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f}")

    if epoch == 299:
        print(f"Epoch {epoch} - Loss finale: {loss:.4f}")


def predict_h1(x, A1, b1, A2, b2):
    z1 = relu(x @ A1.T + b1)
    probs = softmax(z1 @ A2.T + b2)
    return np.argmax(probs, axis=1)


err_train_h1 = np.mean(predict_h1(x_train, A1, b1, A2, b2) != np.argmax(y_train, axis=1))
err_test_h1 = np.mean(predict_h1(x_test,  A1, b1, A2, b2) != np.argmax(y_test, axis=1))
print(f"\nTaux d'erreur H = 1 — Train : {err_train_h1*100:.2f}%  |  Test : {err_test_h1*100:.2f}%")

A1_h1, b1_h1, A2_h1, b2_h1 = A1.copy(), b1.copy(), A2.copy(), b2.copy()


# ══════════════════════════════════════════════════════════════════════════════
# 5. MODÈLE H=2  (2 couches cachées : 784 → 128 → 64 → 10)
# ══════════════════════════════════════════════════════════════════════════════

p1 = 128
p2 = 64

A1 = np.random.randn(p1, 784) * np.sqrt(2 / 784)
b1 = np.zeros(p1)
A2 = np.random.randn(p2, p1) * np.sqrt(2 / p1)
b2 = np.zeros(p2)
A3 = np.random.randn(10, p2) * np.sqrt(2 / p2)
b3 = np.zeros(10)

losses_h2 = []
errors_h2 = []

print("\n" + 20*'═', "MODÈLE H = 2 (p1 = 128, p2 = 64)", 20*'═')

for epoch in range(300):

    # Forward pass
    o1 = x_train @ A1.T + b1
    z1 = relu(o1)
    o2 = z1 @ A2.T + b2
    z2 = relu(o2)
    o3 = z2 @ A3.T + b3
    probs = softmax(o3)

    loss = cross_entropy_loss(probs, y_train)
    losses_h2.append(loss)
    errors_h2.append(np.mean(np.argmax(probs, axis=1) != np.argmax(y_train, axis=1)))

    # Backward pass
    dO3 = (probs - Y) / n
    dA3 = dO3.T @ z2
    db3 = dO3.sum(axis=0)
    dZ2 = dO3 @ A3

    dO2 = dZ2 * relu_deriv(o2)
    dA2 = dO2.T @ z1
    db2 = dO2.sum(axis=0)
    dZ1 = dO2 @ A2

    dO1 = dZ1 * relu_deriv(o1)
    dA1 = dO1.T @ x_train
    db1 = dO1.sum(axis=0)

    A3 -= lr * dA3
    b3 -= lr * db3

    A2 -= lr * dA2
    b2 -= lr * db2

    A1 -= lr * dA1
    b1 -= lr * db1

    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f}")

    if epoch == 299:
        print(f"Epoch {epoch} - Loss finale: {loss:.4f}")


def predict_h2(x, A1, b1, A2, b2, A3, b3):
    z1 = relu(x @ A1.T + b1)
    z2 = relu(z1 @ A2.T + b2)
    probs = softmax(z2 @ A3.T + b3)
    return np.argmax(probs, axis=1)


err_train_h2 = np.mean(predict_h2(x_train, A1, b1, A2, b2, A3, b3) != np.argmax(y_train, axis=1))
err_test_h2 = np.mean(predict_h2(x_test,  A1, b1, A2, b2, A3, b3) != np.argmax(y_test, axis=1))
print(f"\nTaux d'erreur H = 2 — Train : {err_train_h2*100:.2f}%  |  Test : {err_test_h2*100:.2f}%")


# ══════════════════════════════════════════════════════════════════════════════
# 6. Graphiques comparatifs (style simple)
# ══════════════════════════════════════════════════════════════════════════════

epochs_range = np.arange(1, 301)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("MNIST — Comparaison des modèles", fontsize=13)

# ── Graphique 1 : courbes de loss ─────────────────────────────────────────────
axes[0].plot(epochs_range, losses_lin, label='Linéaire')
axes[0].plot(epochs_range, losses_h1,  label='H = 1 (128)')
axes[0].plot(epochs_range, losses_h2,  label='H = 2 (128 -> 64)')
axes[0].set_title("Loss (Cross-Entropy)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True)

# ── Graphique 2 : taux d'erreur train ─────────────────────────────────────────
axes[1].plot(epochs_range, [e*100 for e in errors_lin], label='Linéaire')
axes[1].plot(epochs_range, [e*100 for e in errors_h1],  label='H = 1 (128)')
axes[1].plot(epochs_range, [e*100 for e in errors_h2],  label='H = 2 (128 -> 64)')
axes[1].set_title("Erreur sur l'entrainement")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Erreur (%)")
axes[1].legend()
axes[1].grid(True)

# ── Graphique 3 : barres train vs test ────────────────────────────────────────
modeles = ['Linéaire', 'H = 1', 'H = 2']
err_trains = [err_train_lin*100, err_train_h1*100, err_train_h2*100]
err_tests = [err_test_lin*100,  err_test_h1*100,  err_test_h2*100]

x_pos = np.arange(len(modeles))
width = 0.35

axes[2].bar(x_pos - width/2, err_trains, width, label='Train')
axes[2].bar(x_pos + width/2, err_tests,  width, label='Test')
axes[2].set_title("Erreur finale Train vs Test")
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(modeles)
axes[2].set_ylabel("Erreur (%)")
axes[2].legend()
axes[2].grid(True, axis='y')

for bar, val in zip(axes[2].patches[:3], err_trains):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{val:.2f}%', ha='center', va='bottom', fontsize=8)
for bar, val in zip(axes[2].patches[3:], err_tests):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{val:.2f}%', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join("results", 'mnist_comparaison.png'), dpi=120, bbox_inches='tight')
plt.show()

# ── Résumé console ────────────────────────────────────────────────────────────
print("\n" + 60 * '-')
print(f"{'Modèle':<25} {'Erreur Train':>14} {'Erreur Test':>12}")
print(60*'-')
print(f"{'Linéaire':<25} {err_train_lin*100:>13.2f}% {err_test_lin*100:>11.2f}%")
print(f"{'H = 1 (128)':<25} {err_train_h1*100:>13.2f}% {err_test_h1*100:>11.2f}%")
print(f"{'H = 2 (128 -> 64)':<25} {err_train_h2*100:>13.2f}% {err_test_h2*100:>11.2f}%")
print(60*'-')


def plot_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Prédiction")
    plt.ylabel("Vraie classe")
    plt.savefig(os.path.join("results", title + ".png"), dpi=120, bbox_inches='tight')
    plt.show()

y_true_test = np.argmax(y_test, axis=1)

plot_confusion_matrix(y_true_test, predict_linear(x_test, A, b),
                      "Confusion Matrix - Modèle Linéaire")

plot_confusion_matrix(y_true_test, predict_h1(x_test, A1_h1, b1_h1, A2_h1, b2_h1),
                      "Confusion Matrix - H=1")

plot_confusion_matrix(y_true_test, predict_h2(x_test, A1, b1, A2, b2, A3, b3),
                      "Confusion Matrix - H=2")


def show_misclassified(x, y_true, y_pred, title, n=10):
    mis_idx = np.where(y_true != y_pred)[0]

    plt.figure(figsize=(12, 5))

    for i in range(n):
        idx = mis_idx[i]
        plt.subplot(2, 5, i + 1)
        plt.imshow(x[idx].reshape(28, 28), cmap='gray')
        plt.title(f"V:{y_true[idx]} P:{y_pred[idx]}")
        plt.axis("off")

    plt.suptitle(title)
    plt.tight_layout()

    plt.savefig(os.path.join("results", title.replace(" ", "_") + ".png"), dpi=150, bbox_inches='tight')
    plt.show()


y_pred_lin = predict_linear(x_test, A, b)
y_pred_h1 = predict_h1(x_test, A1_h1, b1_h1, A2_h1, b2_h1)
y_pred_h2 = predict_h2(x_test, A1, b1, A2, b2, A3, b3)

show_misclassified(
    x_test, y_true_test, y_pred_lin,
    title="Exemples de chiffres mal classés - Modèle Linéaire",
    n=10
)
show_misclassified(
    x_test, y_true_test, y_pred_h1,
    title="Exemples de chiffres mal classés - H=1",
    n=10
)
show_misclassified(
    x_test, y_true_test, y_pred_h1,
    title="Exemples de chiffres mal classés - H=1",
    n=10
)


def most_confused_pairs(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    np.fill_diagonal(cm, 0)

    max_idx = np.unravel_index(np.argmax(cm), cm.shape)

    print(f"[{title}]")
    print(f"Plus grande confusion : {max_idx[0]} → {max_idx[1]} ({cm[max_idx]} erreurs)\n")


most_confused_pairs(y_true_test, y_pred_lin, "Linéaire")
most_confused_pairs(y_true_test, y_pred_h1, "H=1")
most_confused_pairs(y_true_test, y_pred_h2, "H=2")

