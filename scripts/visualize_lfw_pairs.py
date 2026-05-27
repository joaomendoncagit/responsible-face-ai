import os
import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_pairs


OUTPUT_DIR = "outputs/pair_visualization"
SAME_DIR = os.path.join(OUTPUT_DIR, "same_person")
DIFF_DIR = os.path.join(OUTPUT_DIR, "different_person")


def ensure_dirs():
    os.makedirs(SAME_DIR, exist_ok=True)
    os.makedirs(DIFF_DIR, exist_ok=True)


def to_uint8(image):
    image = np.asarray(image)

    if image.max() <= 1.0:
        image = image * 255.0

    return np.clip(image, 0, 255).astype(np.uint8)


def make_pair_canvas(img1, img2):
    img1 = to_uint8(img1)
    img2 = to_uint8(img2)

    spacer = np.ones((img1.shape[0], 10, 3), dtype=np.uint8) * 255
    canvas = np.concatenate([img1, spacer, img2], axis=1)

    return canvas


def main(max_same=150, max_diff=150):
    ensure_dirs()

    print("Loading LFW pairs...")

    dataset = fetch_lfw_pairs(
        subset="test",
        color=True,
        resize=1.0,
        funneled=True,
        download_if_missing=True,
    )

    pairs = dataset.pairs
    labels = dataset.target

    same_count = 0
    diff_count = 0

    for idx, (pair, label) in enumerate(zip(pairs, labels)):
        img1, img2 = pair
        canvas = make_pair_canvas(img1, img2)

        if label == 1 and same_count < max_same:
            output_path = os.path.join(SAME_DIR, f"same_pair_{idx}.jpg")
            cv2.imwrite(output_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            same_count += 1

        elif label == 0 and diff_count < max_diff:
            output_path = os.path.join(DIFF_DIR, f"diff_pair_{idx}.jpg")
            cv2.imwrite(output_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            diff_count += 1

        if same_count >= max_same and diff_count >= max_diff:
            break

    print("\nDone.")
    print("Same-person pairs saved:", same_count)
    print("Different-person pairs saved:", diff_count)

    print("\nFolders:")
    print("-", SAME_DIR)
    print("-", DIFF_DIR)


if __name__ == "__main__":
    main()
