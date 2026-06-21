# Deep Learning : MLP, CNN et Modèles Séquentiels

## Présentation

Ce projet a pour objectif de concevoir, implémenter et comparer plusieurs architectures de Deep Learning adaptées à différents types de données :

- Données tabulaires → MLP (Multi-Layer Perceptron)
- Images → CNN (Convolutional Neural Network)
- Séquences → RNN, LSTM, GRU et Seq2Seq

Les expérimentations ont été réalisées sous **PyTorch 2.12.0+cpu** et **Torchvision 0.27.0+cpu** en appliquant une méthodologie rigoureuse garantissant la reproductibilité des résultats.

---

## Objectifs du projet

L'objectif principal est de montrer que la performance d'un modèle dépend fortement de son adéquation avec la structure des données traitées.

Les architectures étudiées exploitent chacune des propriétés spécifiques :

- MLP : données tabulaires numériques.
- CNN : structure spatiale des images.
- RNN / LSTM / GRU : dépendances temporelles et séquentielles.
- Seq2Seq : transformation d'une séquence vers une autre.

---

## Environnement technique

| Composant | Version |
|------------|------------|
| Python | 3.9+ |
| PyTorch | 2.12.0+cpu |
| Torchvision | 0.27.0+cpu |
| NumPy | Utilisé |
| Pandas | Utilisé |
| Scikit-Learn | Utilisé |
| Matplotlib | Utilisé |
| Seaborn | Utilisé |

**Device d'exécution : CPU**

---

## Structure du projet

```text
Projet DL/
│
├── data/
│   ├── FashionMNIST/
│   └── données téléchargées automatiquement
│
├── figures/
│   ├── courbes d'entraînement
│   ├── matrices de confusion
│   └── visualisations diverses
│
├── models/
│   ├── best_mlp.pth
│   ├── best_cnn.pth
│   ├── charlm_rnn.pth
│   ├── charlm_lstm.pth
│   ├── charlm_gru.pth
│   └── seq2seq_sort.pth
│
├── notebooks/
│   ├── 01_mlp_pipeline.py
│   ├── 02_cnn_vision.py
│   └── 03_rnn_seq2seq.py
│
├── Rapport DL.pdf
└── README.md
```

---

# Partie I — MLP et données tabulaires

## Dataset : Dry Bean

Le dataset Dry Bean (UCI Machine Learning Repository) contient :

- 13 611 échantillons
- 16 caractéristiques numériques
- 7 classes de haricots

### Objectif

Prédire l'espèce du haricot à partir de ses caractéristiques morphologiques.

### Architecture étudiée

```text
16 → 128 → 64 → 32 → 7
```

Fonctions utilisées :

- ReLU
- Batch Normalization
- Dropout
- Xavier Initialization

**Nombre de paramètres : 13 191**

### Résultats

| Métrique | Valeur |
|-----------|-----------|
| Accuracy Test | 92,54 % |
| F1-score Macro | 0,94 |

L'étude des initialisations montre qu'une initialisation constante provoque une chute importante des performances (≈ 50 %), illustrant l'importance de la rupture de symétrie des poids.

---

# Partie II — CNN et vision par ordinateur

## Dataset : Fashion-MNIST

- 70 000 images
- Taille : 28×28 pixels
- Niveaux de gris
- 10 classes d'articles vestimentaires

### Objectif

Classifier automatiquement les images d'articles de mode.

### Architecture étudiée

CNN de type LeNet enrichi :

```text
Conv → BN → ReLU → Pool
Conv → BN → ReLU → Pool
Conv → BN → ReLU → Pool
FC → Dropout → FC
```

**Nombre de paramètres : 206 346**

### Résultats

| Modèle | Accuracy |
|-----------|-----------|
| MLP | 89,09 % |
| CNN | 92,61 % |

Le CNN obtient une meilleure précision tout en utilisant environ 2,6 fois moins de paramètres que le MLP.

### Étude ablative

Les expériences analysent l'influence de :

- Padding
- MaxPooling vs AveragePooling
- Nombre de filtres
- Convolutions 1×1

Ces tests permettent d'évaluer l'impact des choix architecturaux sur les performances du réseau.

---

# Partie III — Modèles Séquentiels

Cette partie comporte deux tâches distinctes.

## A. Modèle de langage

### Corpus

**Alice's Adventures in Wonderland**

### Objectif

Prédire le caractère suivant dans une séquence de texte.

### Architectures comparées

- RNN
- LSTM
- GRU

### Métrique

Perplexité (PPL)

### Résultats

| Modèle | Perplexité |
|-----------|-----------|
| RNN | 5,31 |
| LSTM | 5,82 |
| GRU | 4,80 |

Le GRU obtient les meilleures performances sur ce corpus.

---

## B. Seq2Seq — Tri de chiffres

### Objectif

Transformer une séquence de chiffres vers sa version triée.

Exemple :

```text
51428 → 12458
```

### Architecture

- Encodeur LSTM
- Décodeur LSTM
- Teacher Forcing décroissant
- Décodage Greedy
- Beam Search

**Nombre de paramètres : 664 461**

### Résultats

| Métrique | Valeur |
|-----------|-----------|
| Accuracy exacte | 100 % |
| BLEU-1 | 1,0 |

Le modèle apprend parfaitement la tâche de tri de chiffres.

---

# Exécution

Depuis le dossier `notebooks` :

```bash
python 01_mlp_pipeline.py
```

```bash
python 02_cnn_vision.py
```

```bash
python 03_rnn_seq2seq.py
```

Les modèles entraînés sont sauvegardés dans :

```text
models/
```

Les figures générées sont enregistrées dans :

```text
figures/
```

---

# Rapport

Le rapport complet du projet est disponible dans :

```text
Rapport DL.pdf
```

---

# Conclusion

Les résultats obtenus montrent que l'efficacité d'un modèle de Deep Learning dépend fortement de son adéquation avec la structure des données traitées.

- Le MLP est particulièrement adapté aux données tabulaires.
- Le CNN exploite efficacement la structure spatiale des images.
- Les RNN, LSTM, GRU et Seq2Seq permettent de modéliser les dépendances séquentielles.

Ce projet illustre ainsi l'importance du choix de l'architecture en fonction du type de données et du problème étudié.