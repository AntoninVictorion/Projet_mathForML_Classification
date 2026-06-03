import os
import shutil
import pandas as pd

import kagglehub

# Download latest version
path = kagglehub.dataset_download("awsaf49/cbis-ddsm-breast-cancer-image-dataset")

print("Path to dataset files:", path)

CSV_PATH = os.path.join(path, "csv", "mass_case_description_train_set.csv")
IMAGES_DIR = os.path.join(path, "jpeg")

# ── 1. Récupère tous les UIDs utiles depuis le CSV ──
df = pd.read_csv(CSV_PATH)

uids_utiles = set()
for chemin in df['image file path']:
    parties = chemin.replace('\\', '/').split('/')
    uids_utiles.add(parties[-2])

print(f"UIDs utiles dans le CSV : {len(uids_utiles)}")

# ── 2. Parcourt le dossier jpeg et supprime ce qui n'est pas utile ──
dossiers_supprimes = 0
dossiers_gardes = 0

for dossier in os.listdir(IMAGES_DIR):
    chemin_dossier = os.path.join(IMAGES_DIR, dossier)
    if not os.path.isdir(chemin_dossier):
        continue
    if dossier not in uids_utiles:
        shutil.rmtree(chemin_dossier)  # supprime le dossier et son contenu
        dossiers_supprimes += 1
    else:
        dossiers_gardes += 1

print(f"Dossiers supprimés : {dossiers_supprimes}")
print(f"Dossiers conservés : {dossiers_gardes}")
print("Nettoyage terminé ✅")
