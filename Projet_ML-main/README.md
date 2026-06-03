# Projet de Mathématiques pour le Machine Learning

## Objectif
Ce projet a pour but d'implémenter un programme permettant de mettre en œuvre les méthodes d'**apprentissage supervisé**,
et en particulier les **réseaux de neurones convolutifs (CNN)**. 

---

## Bases de données

### 1. MNIST
La base de données **MNIST** (*Modified National Institute of Standards and Technology*) est une base de données de 
chiffres manuscrits (0 à 9). L’objectif sur cette base est la reconnaissance et classification **multi-classe** de chiffres 
manuscrits. 

### 2. CIFAR-10 
**CIFAR-10** (*Canadian Institute for Advanced Research*) est une base de données de référence en vision par ordinateur.
Elle contient un jeu de 60 000 images en couleur de basse résolution (32×32) réparties en 10 classes : avion, 
automobile, oiseau, chat, cerf, chien, grenouille, cheval, bateau et camion. 

### 3. CBIS-DDSM
Enfin, la base **CBIS-DDSM** (*Curated Breast Imaging Subset of DDSM*) contient un ensemble d'images de mammographie 
plus complexes, avec une variabilité importante de texture et d'apparence clinique. L’objectif est la détection de signes
de cancer du sein. 

---

## Structure du code

```bash
.
├── cbis/                          # Dossier lié au dataset CBIS-DDSM (mammographie)
│   ├── cbis.py                        # Script principal pour le dataset CBIS (classification cancer sein)
│   ├── cbis_courbes_cnn.png           # Courbes d'entraînement CNN (loss/accuracy)
│   ├── cbis_matrice_confusion.png     # Matrice de confusion du modèle CBIS
│   └── nettoyage.py                   # Script de preprocessing / nettoyage des données
│
├── cifar/                         # Dossier lié au dataset CIFAR-10 (images en couleurs)
│   ├── comparison.py                  # Comparaison des performances entre image en niveaux de gris et couleurs
│   ├── convolution_layers.py          # Implémentation du réseau de neurones convolutif (CNN)
│   └── convolution_neurons.py         # Implémentation des neurones de convolution
│
├── mnist/                         # Dossier lié au dataset MNIST (chiffres manuscrits)
│   ├── results/                       # Dossier qui contient les résultats d'exécution
│   ├── main.py                        # Script principal pour le dataset MNIST (classification des chiffres manuscrits)
│   ├── mnist_comparaison.png          # Résultats de comparaison sur MNIST
│   └── models.py                      # Définition des modèles (Linéaire et MLP)
│
├── .gitignore                     # Fichiers ignorés par Git
├── README.md                      # Documentation du projet
└── requirements.txt               # Dépendances Python
```

---

## Exécution

### MNIST
```bash
python3 mnist/main.py
```

### CIFAR-10

1. Comparaison des performances des modèles de MNIST entre les images de CIFAR-10 en niveaux de gris et en couleur 
```bash
python3 cifar/comparison.py
```

2. Lancer le modèle de réseaux de neurones convolutifs (CNN)
```bash
python3 cifar/convolution_layers.py
```


### CBIS-DDSM

1. Nettoyer la base de données :
```bash
python3 cbis/nettoyage.py
```

2. Lancer le modèle
```bash
python3 cbis/cbis.py
```

---

## Installation

### 1. Cloner le projet
```bash
git clone <url-du-repo>
```

### 2. Se déplacer dans le répertoire
```bash
cd <nom-du-repo>
```

### 3. Créer un environnement virtuel
```bash
python3 -m venv venv
```

### 4. Activer l'environnement
Mac/Linux :
```bash
source venv/bin/activate
```

Windows :
```bash
venv\Scripts\activate
```

### 5. Installer les dépendances
```bash
pip install -r requirements.txt
```

---

## Dépendances principales

Le projet utilise les bibliothèques suivantes :
* kagglehub — téléchargement et gestion des datasets Kaggle
* matplotlib — visualisations des résultats
* numpy — calcul numérique
* pandas — gestion et analyse des données tabulaires
* Pillow — traitement et manipulation d’images
* scikit-learn — outils de machine learning
* seaborn — visualisations statistiques avancées
* tensorflow — construction et entraînement des réseaux de neurones
