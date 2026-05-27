import os
import cv2
import torch
import numpy as np

from sklearn.datasets import fetch_lfw_pairs

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

from facenet_pytorch import (
    InceptionResnetV1,
    fixed_image_standardization,
)


OUTPUT_DIR = "outputs/classification_results"
METRICS_DIR = "outputs/metrics"

TP_DIR = os.path.join(OUTPUT_DIR, "true_positive")
TN_DIR = os.path.join(OUTPUT_DIR, "true_negative")
FP_DIR = os.path.join(OUTPUT_DIR, "false_positive")
FN_DIR = os.path.join(OUTPUT_DIR, "false_negative")


def ensure_dirs():
    os.makedirs(TP_DIR, exist_ok=True)
    os.makedirs(TN_DIR, exist_ok=True)
    os.makedirs(FP_DIR, exist_ok=True)
    os.makedirs(FN_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)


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


def make_pair_canvas(img1, img2, text):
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

    cv2.putText(
        canvas,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

    return canvas


def save_result(
    pair,
    folder,
    prefix,
    idx,
    label,
    prediction,
    score
):
    img1, img2 = pair

    text = (
        f"GT={label} "
        f"Pred={prediction} "
        f"Sim={score:.3f}"
    )

    canvas = make_pair_canvas(
        img1,
        img2,
        text
    )

    output_path = os.path.join(
        folder,
        f"{prefix}_{idx}.jpg"
    )

    cv2.imwrite(
        output_path,
        cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    )


def select_balanced_indices(
    labels,
    max_same=150,
    max_diff=150
):
    same_indices = np.where(labels == 1)[0]

    diff_indices = np.where(labels == 0)[0]

    selected_indices = np.concatenate([
        same_indices[:max_same],
        diff_indices[:max_diff],
    ])

    return selected_indices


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

    print("\nLabel convention:")
    print("1 = same person")
    print("0 = different person")

    selected_indices = select_balanced_indices(labels)

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    y_true = []
    y_pred = []

    for count, idx in enumerate(selected_indices):

        pair = pairs[idx]
        label = labels[idx]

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

        y_true.append(label)
        y_pred.append(prediction)

        if label == 1 and prediction == 1:

            save_result(
                pair,
                TP_DIR,
                "tp",
                idx,
                label,
                prediction,
                score
            )

            tp += 1

        elif label == 0 and prediction == 0:

            save_result(
                pair,
                TN_DIR,
                "tn",
                idx,
                label,
                prediction,
                score
            )

            tn += 1

        elif label == 0 and prediction == 1:

            save_result(
                pair,
                FP_DIR,
                "fp",
                idx,
                label,
                prediction,
                score
            )

            fp += 1

        else:

            save_result(
                pair,
                FN_DIR,
                "fn",
                idx,
                label,
                prediction,
                score
            )

            fn += 1

        if count % 20 == 0:
            print(f"Processed {count} pairs")

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred)

    recall = recall_score(y_true, y_pred)

    f1 = f1_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)

    metrics_path = os.path.join(
        METRICS_DIR,
        "metrics.txt"
    )

    with open(metrics_path, "w") as f:

        f.write(f"Accuracy : {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall   : {recall:.4f}\n")
        f.write(f"F1-score : {f1:.4f}\n\n")

        f.write("Confusion Matrix\n")
        f.write(str(cm))

    print("\nDone.")

    print("\nClassification Results")
    print("----------------------")

    print("True positives :", tp)
    print("True negatives :", tn)
    print("False positives:", fp)
    print("False negatives:", fn)

    print("\nMetrics")
    print("-------")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nConfusion Matrix")
    print(cm)

    print("\nMetrics saved to:")
    print(metrics_path)


if __name__ == "__main__":
    main()