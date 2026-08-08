"""
Interface interactive (Jupyter/Colab) pour segmenter une lésion cutanée
image par image : upload d'une image, réglage des paramètres à la volée,
visualisation immédiate du contour détecté.

Usage (dans une cellule Jupyter/Colab) :
    %run interactive_widget.py
    # ou : exec(open("interactive_widget.py").read())
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import FloatText, IntText, Button, VBox, Output, FileUpload, Layout
from IPython.display import display

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from acm_segmentation import segment_lesion

# État partagé entre les callbacks des widgets
current_image: np.ndarray | None = None


def load_image(change):
    """Callback : décode l'image uploadée et la stocke dans current_image."""
    global current_image
    if not change.new:
        return

    uploaded_file = list(change.new.values())[0]
    img_array = np.frombuffer(uploaded_file["content"], np.uint8)
    decoded = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    out.clear_output()
    if decoded is None:
        with out:
            print("Erreur : impossible de charger l'image.")
        return

    current_image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    with out:
        print("Image chargée avec succès !")


def apply_segmentation(mu: float, nu: float, num_iterations: int, epsilon: float, step: float):
    """Callback : lance la segmentation sur current_image et affiche le résultat."""
    out.clear_output()

    if current_image is None:
        with out:
            print("Erreur : veuillez charger une image avant de segmenter.")
        return

    with out:
        print("Traitement en cours...")

    level_set = segment_lesion(
        current_image,
        mu=mu,
        nu=nu,
        num_iterations=num_iterations,
        epsilon=epsilon,
        step=step,
    )

    out.clear_output()
    with out:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(current_image)
        axes[0].set_title("Image originale")
        axes[0].axis("off")

        axes[1].imshow(current_image)
        axes[1].contour(level_set, [0], colors="r", linewidths=2)
        axes[1].set_title(f"Segmentation (mu={mu:.2f}, nu={nu:.2e}, eps={epsilon:.2f}, step={step:.2f}, iter={num_iterations})")
        axes[1].axis("off")
        plt.show()


# --- Construction de l'interface ---

upload_button = FileUpload(accept=".jpg,.png", multiple=False)
upload_button.observe(load_image, names="value")

mu_input = FloatText(value=1, description="Mu", layout=Layout(width="240px"))
nu_input = FloatText(value=0.003 * 255 * 255, description="Nu", layout=Layout(width="240px"))
iterations_input = IntText(value=30, description="Iterations", layout=Layout(width="240px"))
epsilon_input = FloatText(value=1, description="Epsilon", layout=Layout(width="240px"))
step_input = FloatText(value=0.1, description="Step", layout=Layout(width="240px"))

apply_button = Button(description="Lancer la segmentation", button_style="success")
out = Output()


def on_button_click(_):
    apply_segmentation(
        mu_input.value,
        nu_input.value,
        iterations_input.value,
        epsilon_input.value,
        step_input.value,
    )


apply_button.on_click(on_button_click)

controls = VBox([upload_button, mu_input, nu_input, iterations_input, epsilon_input, step_input, apply_button])
display(VBox([controls, out]))
