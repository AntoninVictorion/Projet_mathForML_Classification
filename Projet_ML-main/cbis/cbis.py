import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.callbacks import EarlyStopping

# on réutilise les modèles MNIST pour la comparaison
import sys
sys.path.append('../mnist')
import mnist.models as mnist_models

# ─────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────
import random
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20

import kagglehub

# Download latest version
path = kagglehub.dataset_download("awsaf49/cbis-ddsm-breast-cancer-image-dataset")

print("Path to dataset files:", path)

CSV_PATH = os.path.join(path, "csv", "mass_case_description_train_set.csv")
IMAGES_DIR = os.path.join(path, "jpeg")


# ─────────────────────────────────────────
# 2. LECTURE DU CSV ET LABELS BINAIRES
# ─────────────────────────────────────────
df = pd.read_csv(CSV_PATH)

# 0 = bénin, 1 = malin
df['label'] = df['pathology'].apply(
    lambda x: 0 if x in ['BENIGN', 'BENIGN_WITHOUT_CALLBACK'] else 1
)

print("Distribution des classes :")
print(df['label'].value_counts())


# ─────────────────────────────────────────
# 3. MATCHING CSV ↔ IMAGES
# ─────────────────────────────────────────
def extraire_uid(chemin_csv):
    parties = chemin_csv.replace('\\', '/').split('/')
    return parties[-2]


def trouver_image(uid, images_dir):
    dossier = os.path.join(images_dir, uid)
    if not os.path.exists(dossier):
        return None
    for fichier in os.listdir(dossier):
        if fichier.lower().endswith(('.jpg', '.jpeg')):
            return os.path.join(dossier, fichier)
    return None


def charger_image(chemin_csv, images_dir, img_size):
    uid = extraire_uid(chemin_csv)
    chemin_img = trouver_image(uid, images_dir)
    if chemin_img is None:
        return None
    img = Image.open(chemin_img).convert('L')  # niveaux de gris
    img = img.resize(img_size)
    return np.array(img) / 255.0               # normalisation [0, 1]


# ─────────────────────────────────────────
# 4. CHARGEMENT DES IMAGES
# ─────────────────────────────────────────
images, labels, non_trouves = [], [], 0

for _, row in df.iterrows():
    img = charger_image(row['image file path'], IMAGES_DIR, IMG_SIZE)
    if img is not None:
        images.append(img)
        labels.append(row['label'])
    else:
        non_trouves += 1

print(f"\nImages chargées    : {len(images)}")
print(f"Images non trouvées: {non_trouves}")

# Shape CNN : (N, 128, 128, 1)
X_cnn = np.array(images)[..., np.newaxis]
# Shape MLP : (N, 128*128) = (N, 16384) — pour réutiliser les modèles MNIST
X_flat = np.array(images).reshape(len(images), -1)
y = np.array(labels)

# ─────────────────────────────────────────
# 5. SPLIT TRAIN / VALIDATION
# ─────────────────────────────────────────
X_train_cnn, X_val_cnn, y_train, y_val = train_test_split(
    X_cnn, y, test_size=0.2, random_state=42, stratify=y
)
X_train_flat, X_val_flat, _, _ = train_test_split(
    X_flat, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain : {len(X_train_cnn)} | Validation : {len(X_val_cnn)}")

# ─────────────────────────────────────────
# 6. GESTION DU DESEQUILIBRE
# ─────────────────────────────────────────
classes = np.unique(y_train)
poids = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, poids))
print(f"\nPoids des classes : {class_weight_dict}")

# ─────────────────────────────────────────
# 7A. Modèle linéaire (réutilisé depuis MNIST)
# ─────────────────────────────────────────
print("\n" + 20*'═', "MODÈLE LINÉAIRE (adapté MNIST)", 20*'═')

A_lin, b_lin, _ = mnist_models.train_linear_model(
    X_train_flat, y_train,
    num_classes=2, epochs=100, lr=0.1, verbose=False
)
acc_lin_train = mnist_models.accuracy_linear(X_train_flat, y_train, A_lin, b_lin)
acc_lin_val = mnist_models.accuracy_linear(X_val_flat,   y_val,   A_lin, b_lin)
print(f"Linéaire — Train : {(1-acc_lin_train)*100:.2f}% erreur  |  Val : {(1-acc_lin_val)*100:.2f}% erreur")

# ─────────────────────────────────────────
# 7B. Modèle MLP H=1 (réutilisé depuis MNIST)
# ─────────────────────────────────────────
print("\n" + 20*'═', "MODÈLE MLP H=1 (adapté MNIST)", 20*'═')

params_h1, _ = mnist_models.train_mlp(
    X_train_flat, y_train,
    hidden_layers=[128], epochs=100, lr=0.1, verbose=False
)
acc_h1_train = mnist_models.accuracy_mlp(X_train_flat, y_train, params_h1, hidden_layers=[128])
acc_h1_val = mnist_models.accuracy_mlp(X_val_flat,   y_val,   params_h1, hidden_layers=[128])
print(f"MLP H=1 — Train : {(1-acc_h1_train)*100:.2f}% erreur  |  Val : {(1-acc_h1_val)*100:.2f}% erreur")

# ─────────────────────────────────────────
# 7C. Modèle CNN (architecture convolutive)
# ─────────────────────────────────────────
print("\n" + 20*'═', "MODÈLE CNN", 20*'═')


def creer_modele_cnn(input_shape=(128, 128, 1)):
    model = models.Sequential([
        Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')  # sortie binaire
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


model = creer_modele_cnn()
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train_cnn, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val_cnn, y_val),
    class_weight=class_weight_dict,
    callbacks=[early_stop]
)

# ─────────────────────────────────────────
# 8. Comparaison des 3 modèles
# ─────────────────────────────────────────
cnn_val_acc = max(history.history['val_accuracy'])

print("\n" + 60*'-')
print(f"{'Modèle':<25} {'Erreur Train':>14} {'Erreur Val':>12}")
print(60*'-')
print(f"{'Linéaire':<25} {(1-acc_lin_train)*100:>13.2f}% {(1-acc_lin_val)*100:>11.2f}%")
print(f"{'MLP H=1 (128)':<25} {(1-acc_h1_train)*100:>13.2f}% {(1-acc_h1_val)*100:>11.2f}%")
print(f"{'CNN':<25} {'—':>13} {(1-cnn_val_acc)*100:>11.2f}%")
print(60*'-')

# ─────────────────────────────────────────
# 9. Courbes CNN
# ─────────────────────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('CNN — Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('CNN — Loss')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.savefig('cbis_courbes_cnn.png')
plt.show()

# ─────────────────────────────────────────
# 10. MATRICE DE CONFUSION (CNN)
# ─────────────────────────────────────────
y_pred = (model.predict(X_val_cnn) > 0.5).astype(int).flatten()
cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Bénin', 'Malin'],
            yticklabels=['Bénin', 'Malin'])
plt.xlabel('Prédit')
plt.ylabel('Réel')
plt.title('Matrice de confusion — CNN')
plt.savefig('cbis_matrice_confusion.png')
plt.show()

# ─────────────────────────────────────────
# 11. RAPPORT FINAL
# ─────────────────────────────────────────
print("\n=== Rapport de classification (CNN) ===")
print(classification_report(y_val, y_pred, target_names=['Bénin', 'Malin']))

vn, fp, fn, vp = cm.ravel()
print(f"Vrais Positifs  (malin  → malin ) : {vp}")
print(f"Vrais Négatifs  (bénin  → bénin ) : {vn}")
print(f"Faux Positifs   (bénin  → malin ) : {fp}")
print(f"Faux Négatifs   (malin  → bénin ) : {fn}  ← cas critiques en médecine")
print(f"\nRecall Malin : {vp / (vp + fn):.2%} des cancers détectés")
