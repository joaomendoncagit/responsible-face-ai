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


OUTPUT_DIR = "outputs/lime_face_perturbation"


REGION_NAMES = [
    "left_eye",
    "right_eye",
    "nose",
    "mouth",
    "forehead",
]


def ensure_dirs():

    os.makedirs(OUTPUT_DIR, exist_ok=True)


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


def compute_similarity(
    model,
    device,
    img1,
    img2
):

    tensor1 = preprocess_face(img1).to(device)
    tensor2 = preprocess_face(img2).to(device)

    with torch.no_grad():

        emb1 = model(tensor1).cpu().numpy()
        emb2 = model(tensor2).cpu().numpy()

    emb1 = normalize_embedding(emb1)
    emb2 = normalize_embedding(emb2)

    return cosine_similarity(emb1, emb2)


def get_regions(image):

    h, w, _ = image.shape

    regions = {

        "left_eye":
            (20, 45, 55, 85),

        "right_eye":
            (95, 45, 130, 85),

        "nose":
            (60, 70, 100, 120),

        "mouth":
            (45, 115, 115, 150),

        "forehead":
            (35, 5, 125, 40),
    }

    return regions


def perturb_region(
    image,
    coords
):

    perturbed = image.copy()

    x1, y1, x2, y2 = coords

    perturbed[
        y1:y2,
        x1:x2
    ] = 0

    return perturbed


def save_visualization(
    original,
    perturbed,
    region_name,
    original_score,
    perturbed_score,
    output_path
):

    diff = original_score - perturbed_score

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)

    plt.imshow(original)

    plt.title(
        f"Original\nSim={original_score:.3f}"
    )

    plt.axis("off")

    plt.subplot(1, 2, 2)

    plt.imshow(perturbed)

    plt.title(
        f"{region_name}\nDrop={diff:.3f}"
    )

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(output_path)

    plt.close()


def analyze_pair(
    model,
    device,
    img1,
    img2,
    pair_name
):

    original_score = compute_similarity(
        model,
        device,
        img1,
        img2
    )

    regions = get_regions(img1)

    results = []

    for region_name, coords in regions.items():

        perturbed = perturb_region(
            img1,
            coords
        )

        perturbed_score = compute_similarity(
            model,
            device,
            perturbed,
            img2
        )

        score_drop = (
            original_score - perturbed_score
        )

        results.append(
            (region_name, score_drop)
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"{pair_name}_{region_name}.png"
        )

        save_visualization(
            img1,
            perturbed,
            region_name,
            original_score,
            perturbed_score,
            output_path
        )

    return results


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

    selected_pairs = []

    for idx, (pair, label) in enumerate(zip(pairs, labels)):

        if len(selected_pairs) >= 4:
            break

        selected_pairs.append(
            (idx, pair, label)
        )

    report_path = os.path.join(
        OUTPUT_DIR,
        "perturbation_report.txt"
    )

    with open(report_path, "w") as f:

        for idx, pair, label in selected_pairs:

            img1, img2 = pair

            pair_name = f"pair_{idx}"

            results = analyze_pair(
                model,
                device,
                img1,
                img2,
                pair_name
            )

            results = sorted(
                results,
                key=lambda x: x[1],
                reverse=True
            )

            f.write(
                f"\nPair {idx}\n"
            )

            f.write(
                f"Ground Truth: {label}\n"
            )

            for region_name, drop in results:

                f.write(
                    f"{region_name}: "
                    f"{drop:.4f}\n"
                )

            f.write("\n")

    print("\nDone.")

    print("\nReport saved to:")
    print(report_path)


if __name__ == "__main__":
    main()
