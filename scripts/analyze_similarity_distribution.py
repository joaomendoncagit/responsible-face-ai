import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_lfw_pairs

from facenet_pytorch import (
    InceptionResnetV1,
    fixed_image_standardization,
)


OUTPUT_DIR = "outputs/similarity_analysis"

HISTOGRAM_PATH = os.path.join(
    OUTPUT_DIR,
    "similarity_histogram.png"
)

STATS_PATH = os.path.join(
    OUTPUT_DIR,
    "similarity_statistics.txt"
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

    score = cosine_similarity(emb1, emb2)

    return score


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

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

    same_scores = []
    diff_scores = []

    for idx, (pair, label) in enumerate(zip(pairs, labels)):

        img1, img2 = pair

        score = compute_similarity(
            model,
            device,
            img1,
            img2
        )

        if label == 1:
            same_scores.append(score)

        else:
            diff_scores.append(score)

        if idx % 100 == 0:
            print(f"Processed {idx} pairs")

    same_scores = np.array(same_scores)
    diff_scores = np.array(diff_scores)

    plt.figure(figsize=(10, 6))

    plt.hist(
        same_scores,
        bins=40,
        alpha=0.6,
        label="Same person"
    )

    plt.hist(
        diff_scores,
        bins=40,
        alpha=0.6,
        label="Different person"
    )

    plt.axvline(
        x=0.45,
        linestyle="--",
        linewidth=2,
        label="Threshold = 0.45"
    )

    plt.xlabel("Cosine Similarity")
    plt.ylabel("Frequency")

    plt.title(
        "Similarity Distribution for Face Verification"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(HISTOGRAM_PATH)

    plt.close()

    same_mean = np.mean(same_scores)
    same_std = np.std(same_scores)

    diff_mean = np.mean(diff_scores)
    diff_std = np.std(diff_scores)

    with open(STATS_PATH, "w") as f:

        f.write("Similarity Statistics\n")
        f.write("---------------------\n\n")

        f.write(
            f"Same-person mean similarity : "
            f"{same_mean:.4f}\n"
        )

        f.write(
            f"Same-person std similarity  : "
            f"{same_std:.4f}\n\n"
        )

        f.write(
            f"Different-person mean similarity : "
            f"{diff_mean:.4f}\n"
        )

        f.write(
            f"Different-person std similarity  : "
            f"{diff_std:.4f}\n"
        )

    print("\nDone.")

    print("\nHistogram saved to:")
    print(HISTOGRAM_PATH)

    print("\nStatistics saved to:")
    print(STATS_PATH)

    print("\nSummary")
    print("-------")

    print(
        f"Same-person mean similarity : "
        f"{same_mean:.4f}"
    )

    print(
        f"Different-person mean similarity : "
        f"{diff_mean:.4f}"
    )


if __name__ == "__main__":
    main()