import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_lfw_pairs

from facenet_pytorch import (
    InceptionResnetV1,
    fixed_image_standardization,
)

import torch.nn.functional as F


OUTPUT_DIR = "outputs/gradcam_analysis"


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = None
        self.backward_handle = None

        self.register_hooks()

    def register_hooks(self):

        def forward_hook(module, input, output):

            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):

            self.gradients = grad_output[0].detach()

        self.forward_handle = (
            self.target_layer.register_forward_hook(
                forward_hook
            )
        )

        self.backward_handle = (
            self.target_layer.register_full_backward_hook(
                backward_hook
            )
        )

    def remove_hooks(self):

        self.forward_handle.remove()
        self.backward_handle.remove()

    def generate(self, score):

        self.model.zero_grad()

        score.backward(retain_graph=True)

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(
            activations.shape[1:],
            device=activations.device
        )

        for i, w in enumerate(weights):

            cam += w * activations[i]

        cam = F.relu(cam)

        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        return cam.detach().cpu().numpy()


def ensure_dirs():

    categories = [
        "false_positive",
        "false_negative",
        "true_positive",
        "true_negative",
    ]

    for category in categories:

        os.makedirs(
            os.path.join(OUTPUT_DIR, category),
            exist_ok=True
        )


def to_uint8(image):

    image = np.asarray(image)

    if image.max() <= 1.0:
        image = image * 255.0

    return np.clip(image, 0, 255).astype(np.uint8)


def preprocess_face(image):

    image = to_uint8(image)

    image = cv2.resize(image, (160, 160))

    tensor = torch.tensor(image).permute(2, 0, 1).float()

    tensor = fixed_image_standardization(tensor)

    return tensor.unsqueeze(0)


def normalize_embedding(embedding):

    embedding = embedding.flatten()

    norm = np.linalg.norm(embedding)

    return embedding / norm


def cosine_similarity(a, b):

    return float(np.dot(a, b))


def apply_heatmap(image, cam):

    image = to_uint8(image)

    cam = cv2.resize(
        cam,
        (image.shape[1], image.shape[0])
    )

    heatmap = np.uint8(255 * cam)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        image,
        0.6,
        heatmap,
        0.4,
        0
    )

    return overlay


def save_visualization(
    original,
    overlay,
    output_path
):

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)

    plt.imshow(original)

    plt.title("Original")

    plt.axis("off")

    plt.subplot(1, 2, 2)

    plt.imshow(overlay)

    plt.title("Grad-CAM")

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(output_path)

    plt.close()


def main(threshold=0.45):

    ensure_dirs()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    print("\nLoading FaceNet model...")

    model = InceptionResnetV1(
        pretrained="vggface2"
    ).eval().to(device)

    print("Model loaded successfully.")

    target_layer = model.conv2d_4a

    gradcam = GradCAM(
        model,
        target_layer
    )

    print("\nLoading LFW pairs...")

    dataset = fetch_lfw_pairs(
        subset="test",
        color=True,
        resize=1.0,
        funneled=True,
        download_if_missing=True,
    )

    pairs = dataset.pairs
    labels = dataset.target

    print("Dataset loaded successfully.")

    saved_counts = {
        "false_positive": 0,
        "false_negative": 0,
        "true_positive": 0,
        "true_negative": 0,
    }

    for idx, (pair, label) in enumerate(zip(pairs, labels)):

        img1, img2 = pair

        tensor1 = preprocess_face(img1).to(device)
        tensor2 = preprocess_face(img2).to(device)

        emb1 = model(tensor1)
        emb2 = model(tensor2)

        emb1_np = normalize_embedding(
            emb1.detach().cpu().numpy()
        )

        emb2_np = normalize_embedding(
            emb2.detach().cpu().numpy()
        )

        similarity = cosine_similarity(
            emb1_np,
            emb2_np
        )

        prediction = (
            1 if similarity >= threshold else 0
        )

        if label == 1 and prediction == 1:
            category = "true_positive"

        elif label == 0 and prediction == 0:
            category = "true_negative"

        elif label == 0 and prediction == 1:
            category = "false_positive"

        else:
            category = "false_negative"

        if saved_counts[category] >= 2:
            continue

        cam1 = gradcam.generate(emb1.sum())
        cam2 = gradcam.generate(emb2.sum())

        overlay1 = apply_heatmap(img1, cam1)
        overlay2 = apply_heatmap(img2, cam2)

        output_dir = os.path.join(
            OUTPUT_DIR,
            category
        )

        save_visualization(
            to_uint8(img1),
            overlay1,
            os.path.join(
                output_dir,
                f"{idx}_left_gradcam.png"
            )
        )

        save_visualization(
            to_uint8(img2),
            overlay2,
            os.path.join(
                output_dir,
                f"{idx}_right_gradcam.png"
            )
        )

        saved_counts[category] += 1

        print(
            f"Saved Grad-CAM for {category}: {idx}"
        )

        if all(v >= 2 for v in saved_counts.values()):
            break

    gradcam.remove_hooks()

    print("\nDone.")


if __name__ == "__main__":
    main()