"""
Segmentation de lésions cutanées par contour actif de Chan-Vese (ACM),
sans apprentissage supervisé — la lésion est isolée par évolution d'une
courbe qui minimise la variance d'intensité à l'intérieur/extérieur du contour.

Référence : Chan, T.F. & Vese, L.A. (2001), "Active contours without edges".
"""

from __future__ import annotations

import cv2
import numpy as np


def mat_math(input_array: np.ndarray, operation: str) -> np.ndarray:
    """Applique une opération mathématique élément par élément sur un array.

    Utilisé pour calculer la fonction de Heaviside régularisée (atan) et les
    normes de gradient (sqrt) dans la mise à jour du contour.
    """
    if operation == "atan":
        return np.arctan(input_array)
    elif operation == "sqrt":
        return np.sqrt(input_array)
    return input_array


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Prépare une image RGB pour la segmentation.

    - Conversion en niveaux de gris (le modèle de Chan-Vese travaille sur l'intensité)
    - CLAHE (Contrast Limited Adaptive Histogram Equalization) : renforce le contraste
      local, utile sur les images dermatologiques où la lésion se distingue parfois
      peu de la peau environnante
    - Léger flou gaussien : réduit le bruit qui pourrait faire diverger le contour
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(clahe, (5, 5), 0)


def chan_vese_step(
    level_set: np.ndarray,
    image: np.ndarray,
    mu: float,
    nu: float,
    epsilon: float,
    step: float,
) -> np.ndarray:
    """Effectue une itération de mise à jour du contour actif (level set).

    Paramètres
    ----------
    level_set : la fonction de niveau actuelle (même forme que `image`),
        dont le contour zéro représente la frontière de la lésion détectée
    image : image d'entrée prétraitée (niveaux de gris)
    mu : poids du terme de régularisation (pénalise les contours trop irréguliers)
    nu : poids du terme de longueur (pénalise les contours trop longs/complexes)
    epsilon : largeur de régularisation de la fonction de Heaviside/Dirac
    step : pas de temps de la mise à jour (trop grand -> instable, trop petit -> lent)
    """
    Drc = (epsilon / np.pi) / (epsilon**2 + level_set**2)
    Hea = 0.5 * (1 + (2 / np.pi) * mat_math(level_set / epsilon, "atan"))

    Iy, Ix = np.gradient(level_set)
    s = mat_math(Ix**2 + Iy**2, "sqrt") + 1e-6
    Nx, Ny = Ix / s, Iy / s
    Mxx, Nxx = np.gradient(Nx)
    Nyy, Myy = np.gradient(Ny)
    curvature = Nxx + Nyy

    length_term = nu * Drc * curvature
    laplacian = cv2.Laplacian(level_set, -1)
    penalty_term = mu * (laplacian - curvature)

    # Intensité moyenne à l'intérieur (C1) / à l'extérieur (C2) du contour actuel
    c1 = (Hea * image).sum() / Hea.sum()
    c2 = ((1 - Hea) * image).sum() / (1 - Hea).sum()
    region_term = Drc * (-1 * (image - c1) ** 2 + 1 * (image - c2) ** 2)

    return level_set + step * (length_term + penalty_term + region_term)


def segment_lesion(
    image: np.ndarray,
    mu: float = 1.0,
    nu: float = 0.003 * 255 * 255,
    num_iterations: int = 30,
    epsilon: float = 1.0,
    step: float = 0.1,
    init_box: tuple[int, int, int, int] = (50, 150, 50, 150),
) -> np.ndarray:
    """Segmente une lésion sur une image RGB et retourne le level set final.

    Le contour zéro de la fonction retournée (utilisable avec
    `matplotlib.pyplot.contour(level_set, [0])`) délimite la lésion détectée.

    `init_box` : (y_min, y_max, x_min, x_max) de la région rectangulaire
    initiale à partir de laquelle le contour commence à évoluer. À ajuster
    si la lésion n'est pas centrée sur l'image.
    """
    preprocessed = preprocess_image(image)

    y_min, y_max, x_min, x_max = init_box
    level_set = np.ones_like(preprocessed, dtype=np.float64)
    level_set[y_min:y_max, x_min:x_max] = -1
    level_set = -level_set

    for _ in range(num_iterations):
        level_set = chan_vese_step(level_set, preprocessed, mu, nu, epsilon, step)

    return level_set
