# 🔬 Melanoma Segmentation — Active Contour Model

Segmentation de lésions cutanées (mélanomes) sur images dermatologiques RGB, par **contour actif de Chan-Vese** — une méthode non supervisée, sans réseau de neurones ni phase d'entraînement.

## 🎯 Principe

Le modèle de Chan-Vese fait évoluer une courbe (le "contour actif") pour qu'elle sépare l'image en deux régions d'intensité aussi homogènes que possible — typiquement, la lésion (plus sombre) et la peau environnante. Contrairement à une segmentation par deep learning, aucune donnée annotée n'est nécessaire pour l'entraînement : seuls quelques paramètres (`mu`, `nu`, `epsilon`, `step`, nombre d'itérations) contrôlent la façon dont le contour évolue.

Référence : Chan, T.F. & Vese, L.A. (2001), *"Active contours without edges"*.

## 🛠️ Stack technique

- **OpenCV** — prétraitement (CLAHE, flou gaussien) et calculs (Laplacien)
- **NumPy** — implémentation numérique de l'algorithme de contour actif
- **ipywidgets** — interface interactive pour Jupyter/Colab
- Python 3.10+

## 📦 Données

Conçu pour des images RGB de lésions cutanées (ex. dataset [Skin Cancer MNIST / ISIC sur Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)). La méthode étant non supervisée, elle fonctionne image par image, sans nécessiter de masques de vérité terrain pour s'exécuter (utile seulement si tu veux évaluer la qualité de la segmentation).

## 🚀 Installation

```bash
git clone https://github.com/kenza-siahmed/melanoma-segmentation-acm.git
cd melanoma-segmentation-acm
python -m venv venv
source venv/bin/activate  # sous Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## 🔍 Utilisation

### En ligne de commande

```bash
python scripts/segment.py --image chemin/vers/lesion.jpg
python scripts/segment.py --image lesion.jpg --iterations 50 --mu 1.5 --output resultat.png
```

Paramètres ajustables : `--mu`, `--nu`, `--iterations`, `--epsilon`, `--step`, `--init-box` (région rectangulaire initiale du contour — à ajuster si la lésion n'est pas centrée sur l'image).

### Interface interactive (Jupyter/Colab)

```bash
jupyter notebook notebooks/demo_colab.ipynb
```

Ou directement sur [Google Colab](https://colab.research.google.com) en uploadant `notebooks/demo_colab.ipynb`. Permet d'uploader une image et d'ajuster les paramètres à la volée, avec visualisation immédiate du contour.

## 💡 Comprendre les paramètres

| Paramètre | Effet |
|---|---|
| `mu` | Poids de régularisation — plus élevé = contour plus lisse, moins sensible au bruit |
| `nu` | Poids de longueur — plus élevé = contour plus court et compact |
| `epsilon` | Largeur de régularisation de la fonction de Heaviside/Dirac |
| `step` | Pas de temps de la mise à jour — trop grand = instable, trop petit = lent à converger |
| `iterations` | Nombre d'itérations d'évolution du contour |
| `init_box` | Région rectangulaire de départ du contour — à rapprocher de la lésion si besoin |

## ⚠️ Limites

Ce projet est à visée d'apprentissage et de démonstration technique. Il n'est **pas destiné à un usage clinique** : le diagnostic de mélanome doit toujours être posé par un dermatologue qualifié, généralement avec des examens complémentaires (dermoscopie, biopsie).

## 📁 Structure du projet

```
melanoma-segmentation-acm/
├── README.md
├── requirements.txt
├── src/
│   └── acm_segmentation.py       # algorithme de segmentation (Chan-Vese + prétraitement)
├── scripts/
│   └── segment.py                 # CLI : segmentation d'une image en ligne de commande
└── notebooks/
    ├── interactive_widget.py      # interface ipywidgets (upload + réglages + visualisation)
    └── demo_colab.ipynb           # notebook prêt à l'emploi sur Colab
```
