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


OUTPUT_DIR = "outputs/cnn_activation_clean"


activations = {}


def get_activation(name):

    def hook(model, input, output):
        activations[name] = output.detach()

    return hook


def ensure_dirs():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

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


def save_original_pair(
    img1,
    img2,
    output_path
):

    img1 = to_uint8(img1)
    img2 = to_uint8(img2)

    spacer = np.ones(
        (img1.shape[0], 10, 3),
        dtype=np.uint8
    ) * 255

    canvas = np.concatenate(
        [img1, spacer, img2],
        axis=1
    )

    cv2.imwrite(
        output_path,
        cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    )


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

    target_layer = model.conv2d_1a

    hook = target_layer.register_forward_hook(
        get_activation("conv2d_1a")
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

    selected_examples = {
        "false_positive": [],
        "false_negative": [],
        "true_positive": [],
        "true_negative": [],
    }

    for idx, (pair, label) in enumerate(zip(pairs, labels)):

        img1, img2 = pair

        tensor1 = preprocess_face(img1).to(device)
        tensor2 = preprocess_face(img2).to(device)

        with torch.no_grad():

            emb1 = model(tensor1).cpu().numpy()
            emb2 = model(tensor2).cpu().numpy()

        emb1 = normalize_embedding(emb1)
        emb2 = normalize_embedding(emb2)

        score = cosine_similarity(emb1, emb2)

        prediction = 1 if score >= threshold else 0

        if label == 1 and prediction == 1:

            if len(selected_examples["true_positive"]) < 2:

                selected_examples["true_positive"].append(
                    (idx, pair)
                )

        elif label == 0 and prediction == 0:

            if len(selected_examples["true_negative"]) < 2:

                selected_examples["true_negative"].append(
                    (idx, pair)
                )

        elif label == 0 and prediction == 1:

            if len(selected_examples["false_positive"]) < 2:

                selected_examples["false_positive"].append(
                    (idx, pair)
                )

        else:

            if len(selected_examples["false_negative"]) < 2:

                selected_examples["false_negative"].append(
                    (idx, pair)
                )

        total_examples = sum(
            len(v)
            for v in selected_examples.values()
        )

        if total_examples >= 8:
            break

    for category, examples in selected_examples.items():

        print(f"\nProcessing {category}")

        category_dir = os.path.join(
            OUTPUT_DIR,
            category
        )

        for idx, pair in examples:

            img1, img2 = pair

            pair_path = os.path.join(
                category_dir,
                f"{idx}_pair.jpg"
            )

            save_original_pair(
                img1,
                img2,
                pair_path
            )

            for side, image in zip(
                ["left", "right"],
                [img1, img2]
            ):

                tensor = preprocess_face(
                    image
                ).to(device)

                with torch.no_grad():
                    model(tensor)

                fmap = activations["conv2d_1a"]

                activation_path = os.path.join(
                    category_dir,
                    f"{idx}_{side}_activation.png"
                )

                visualize_feature_maps(
                    fmap,
                    activation_path
                )

                print(
                    "Saved:",
                    activation_path
                )

    hook.remove()

    print("\nDone.")


if __name__ == "__main__":
    main()
