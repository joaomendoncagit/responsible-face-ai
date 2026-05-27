import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from facenet_pytorch import (
    InceptionResnetV1,
    fixed_image_standardization,
)


INPUT_DIRS = {
    "false_positive":
        "outputs/classification_results/false_positive",

    "false_negative":
        "outputs/classification_results/false_negative",

    "true_positive":
        "outputs/classification_results/true_positive",

    "true_negative":
        "outputs/classification_results/true_negative",
}


OUTPUT_DIR = "outputs/cnn_activation_analysis"


activations = {}


def get_activation(name):

    def hook(model, input, output):
        activations[name] = output.detach()

    return hook


def ensure_dirs():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for category in INPUT_DIRS.keys():

        os.makedirs(
            os.path.join(OUTPUT_DIR, category),
            exist_ok=True
        )


def preprocess_face(image):

    image = cv2.resize(image, (160, 160))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    tensor = torch.tensor(image).permute(2, 0, 1).float()

    tensor = fixed_image_standardization(tensor)

    return tensor.unsqueeze(0)


def visualize_feature_maps(
    activation_tensor,
    output_path,
    max_maps=16
):

    fmap = activation_tensor.squeeze(0)

    num_channels = min(
        fmap.shape[0],
        max_maps
    )

    cols = 4
    rows = int(np.ceil(num_channels / cols))

    plt.figure(figsize=(10, 10))

    for i in range(num_channels):

        plt.subplot(rows, cols, i + 1)

        img = fmap[i].cpu().numpy()

        img = (
            img - img.min()
        ) / (
            img.max() - img.min() + 1e-8
        )

        plt.imshow(img, cmap="viridis")

        plt.axis("off")

        plt.title(f"Map {i}")

    plt.tight_layout()

    plt.savefig(output_path)

    plt.close()


def process_category(
    model,
    device,
    category,
    max_images=3
):

    input_dir = INPUT_DIRS[category]

    output_dir = os.path.join(
        OUTPUT_DIR,
        category
    )

    image_files = sorted(
        os.listdir(input_dir)
    )[:max_images]

    print(f"\nProcessing category: {category}")

    for filename in image_files:

        path = os.path.join(
            input_dir,
            filename
        )

        image = cv2.imread(path)

        if image is None:
            continue

        left_face = image[:, :250]

        tensor = preprocess_face(
            left_face
        ).to(device)

        with torch.no_grad():
            model(tensor)

        fmap = activations["conv2d_1a"]

        output_path = os.path.join(
            output_dir,
            filename.replace(".jpg", "_activation.png")
        )

        visualize_feature_maps(
            fmap,
            output_path
        )

        print("Saved:", output_path)


def main():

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

    target_layer = model.conv2d_1a

    hook = target_layer.register_forward_hook(
        get_activation("conv2d_1a")
    )

    for category in INPUT_DIRS.keys():

        process_category(
            model,
            device,
            category
        )

    hook.remove()

    print("\nDone.")


if __name__ == "__main__":
    main()