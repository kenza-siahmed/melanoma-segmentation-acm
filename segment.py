"""
Segmente une lésion cutanée sur une image RGB, en ligne de commande
(sans notebook ni widgets), et sauvegarde le résultat annoté.

Usage :
    python scripts/segment.py --image chemin/vers/lesion.jpg
    python scripts/segment.py --image lesion.jpg --iterations 50 --mu 1.5 --output resultat.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from acm_segmentation import segment_lesion


def main():
    parser = argparse.ArgumentParser(description="Segmentation de lésion cutanée par Active Contour Model")
    parser.add_argument("--image", type=str, required=True, help="Chemin vers l'image RGB à segmenter")
    parser.add_argument("--output", type=str, default=None, help="Chemin de sauvegarde du résultat (par défaut : affichage seulement)")
    parser.add_argument("--mu", type=float, default=1.0, help="Poids du terme de régularisation du contour")
    parser.add_argument("--nu", type=float, default=0.003 * 255 * 255, help="Poids du terme de longueur du contour")
    parser.add_argument("--iterations", type=int, default=30, help="Nombre d'itérations d'évolution du contour")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Largeur de régularisation (Heaviside/Dirac)")
    parser.add_argument("--step", type=float, default=0.1, help="Pas de temps de la mise à jour")
    parser.add_argument(
        "--init-box",
        type=int,
        nargs=4,
        default=[50, 150, 50, 150],
        metavar=("Y_MIN", "Y_MAX", "X_MIN", "X_MAX"),
        help="Région rectangulaire initiale du contour (à ajuster si la lésion n'est pas centrée)",
    )

    args = parser.parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise FileNotFoundError(f"Impossible de charger l'image : {args.image}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    print(f"Segmentation en cours ({args.iterations} itérations)...")
    level_set = segment_lesion(
        image,
        mu=args.mu,
        nu=args.nu,
        num_iterations=args.iterations,
        epsilon=args.epsilon,
        step=args.step,
        init_box=tuple(args.init_box),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(image)
    axes[0].set_title("Image originale")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].contour(level_set, [0], colors="r", linewidths=2)
    axes[1].set_title(f"Segmentation (mu={args.mu}, iter={args.iterations})")
    axes[1].axis("off")

    plt.tight_layout()

    if args.output:
        plt.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"✅ Résultat sauvegardé : {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
