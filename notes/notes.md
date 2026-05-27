# Project Notes

These notes document the development process of the project from start to finish.

The goal was to build a face verification pipeline and analyze explainability using CNN activations, Grad-CAM, and LIME-style perturbation analysis.

---

# Initial Project Structure

Created the following structure:

```text
responsible-face-ai/
|
|- .github/
|- notes/
|  |- notes.md
|  |- screenshots/
|
|- outputs/
|
|- scripts/
|
|- requirements.txt
|- README.md
|- .gitignore
|- venv/
```

---

# Virtual Environment Setup

Created virtual environment:

```bash
python -m venv venv
```

Activated environment:

```bash
source venv/bin/activate
```

Upgraded pip:

```bash
python -m pip install --upgrade pip
```

Installed dependencies:

```bash
pip install -r requirements.txt
```

Dependency check:

```bash
python -c "import torch, torchvision, cv2, sklearn, facenet_pytorch, mediapipe, lime; print('OK')"
```

Output:

```text
OK
```

Python version:

```bash
python --version
```

Output:

```text
Python 3.12.3
```

---

# Pair Visualization

Script:

```text
scripts/visualize_lfw_pairs.py
```

Command:

```bash
python scripts/visualize_lfw_pairs.py
```

Purpose:

- Load LFW pairs
- Save same-person examples
- Save different-person examples

Outputs:

```text
outputs/pair_visualization/same_person/
outputs/pair_visualization/different_person/
```

---

# Face Verification Pipeline

Script:

```text
scripts/face_verification.py
```

Purpose:

- Load FaceNet
- Extract embeddings
- Compute cosine similarity
- Apply threshold classification
- Save TP/TN/FP/FN examples
- Compute metrics

Command:

```bash
python scripts/face_verification.py
```

Output:

```text
Using device: cpu

Loading FaceNet model...
Model loaded successfully.

Loading LFW pairs...
Dataset loaded successfully.

Label convention:
1 = same person
0 = different person

Processed 0 pairs
Processed 20 pairs
Processed 40 pairs
Processed 60 pairs
Processed 80 pairs
Processed 100 pairs
Processed 120 pairs
Processed 140 pairs
Processed 160 pairs
Processed 180 pairs
Processed 200 pairs
Processed 220 pairs
Processed 240 pairs
Processed 260 pairs
Processed 280 pairs

Done.

Classification Results
----------------------

True positives : 142
True negatives : 148
False positives: 2
False negatives: 8

Metrics
-------

Accuracy : 0.9667
Precision: 0.9861
Recall   : 0.9467
F1-score : 0.9660

Confusion Matrix
[[148   2]
 [  8 142]]

Metrics saved to:
outputs/metrics/metrics.txt
```

Main observations:

- Very strong overall accuracy
- False negatives happened mostly under:
  - illumination changes
  - pose variation
  - expression changes
- False positives happened mostly between visually similar faces

---

# Manual Failure Analysis

Observed false negative examples:

- fn_42:
  - brightness change
  - pose variation

- fn_46:
  - mouth open
  - expression variation

- fn_59:
  - mouth slightly open

- fn_60:
  - illumination change
  - pose variation

- fn_95:
  - eye visibility difference
  - hair occlusion

- fn_120:
  - zoom difference
  - pose mismatch

- fn_130:
  - smiling expression
  - illumination change

- fn_148:
  - strong brightness difference
  - pose variation

Observed false positive examples:

- fp_517:
  - very similar eyes
  - very similar nose geometry

- fp_618:
  - similar eyes
  - similar cheeks
  - similar nose structure

---

# Similarity Distribution Analysis

Script:

```text
scripts/analyze_similarity_distribution.py
```

Command:

```bash
python scripts/analyze_similarity_distribution.py
```

Output:

```text
Using device: cpu

Loading FaceNet model...
Model loaded successfully.

Loading LFW pairs...
Dataset loaded successfully.

Processed 0 pairs
Processed 100 pairs
Processed 200 pairs
Processed 300 pairs
Processed 400 pairs
Processed 500 pairs
Processed 600 pairs
Processed 700 pairs
Processed 800 pairs
Processed 900 pairs

Done.

Histogram saved to:
outputs/similarity_analysis/similarity_histogram.png

Statistics saved to:
outputs/similarity_analysis/similarity_statistics.txt

Summary
-------

Same-person mean similarity : 0.7504
Different-person mean similarity : 0.0339
```

Statistics:

```text
Similarity Statistics
---------------------

Same-person mean similarity : 0.7504
Same-person std similarity  : 0.1252

Different-person mean similarity : 0.0339
Different-person std similarity  : 0.1612
```

Main observations:

- Strong separation between classes
- Some overlap still exists
- Borderline overlap creates FP/FN cases
- Threshold 0.45 works reasonably well

---

# CNN Activation Analysis

Initial script:

```text
scripts/cnn_activation_analysis.py
```

Problem discovered:

- activation maps were contaminated by:
  - separator lines
  - text overlays
  - labels

Created improved version:

```text
scripts/cnn_activation_clean.py
```

Command:

```bash
python scripts/cnn_activation_clean.py
```

Output:

```text
Using device: cpu

Loading FaceNet model...
Model loaded successfully.

Loading LFW pairs...
Dataset loaded successfully.

Processing false_positive
Saved: outputs/cnn_activation_clean/false_positive/517_left_activation.png
Saved: outputs/cnn_activation_clean/false_positive/517_right_activation.png
Saved: outputs/cnn_activation_clean/false_positive/618_left_activation.png
Saved: outputs/cnn_activation_clean/false_positive/618_right_activation.png

Processing false_negative
Saved: outputs/cnn_activation_clean/false_negative/42_left_activation.png
Saved: outputs/cnn_activation_clean/false_negative/42_right_activation.png
Saved: outputs/cnn_activation_clean/false_negative/46_left_activation.png
Saved: outputs/cnn_activation_clean/false_negative/46_right_activation.png

Processing true_positive
Saved: outputs/cnn_activation_clean/true_positive/0_left_activation.png
Saved: outputs/cnn_activation_clean/true_positive/0_right_activation.png
Saved: outputs/cnn_activation_clean/true_positive/1_left_activation.png
Saved: outputs/cnn_activation_clean/true_positive/1_right_activation.png

Processing true_negative
Saved: outputs/cnn_activation_clean/true_negative/500_left_activation.png
Saved: outputs/cnn_activation_clean/true_negative/500_right_activation.png
Saved: outputs/cnn_activation_clean/true_negative/501_left_activation.png
Saved: outputs/cnn_activation_clean/true_negative/501_right_activation.png

Done.
```

Main observations:

- Early CNN layers strongly activate around:
  - eyes
  - facial contours
  - wrinkles
  - nose bridge
  - mouth edges

- Illumination changes destabilize activations

- Expression changes alter lower-face activations

- Upper-face structure appears highly important

---

# Grad-CAM Analysis

Script:

```text
scripts/gradcam_face_analysis.py
```

Command:

```bash
python scripts/gradcam_face_analysis.py
```

Output:

```text
Using device: cpu

Loading FaceNet model...
Model loaded successfully.

Loading LFW pairs...
Dataset loaded successfully.

Saved Grad-CAM for true_positive: 0
Saved Grad-CAM for true_positive: 1
Saved Grad-CAM for false_negative: 42
Saved Grad-CAM for false_negative: 46
Saved Grad-CAM for true_negative: 500
Saved Grad-CAM for true_negative: 501
Saved Grad-CAM for false_positive: 517
Saved Grad-CAM for false_positive: 618

Done.
```

Main observations:

- Eyes consistently dominate attention maps
- Mouth becomes important during expression variation
- Illumination affects heatmap stability
- Hair is not the dominant feature
- FP examples occur mainly due to similar eye and nose geometry
- Upper facial structure is heavily used by the model

---

# LIME-style Perturbation Analysis

Script:

```text
scripts/lime_face_perturbation.py
```

Command:

```bash
python scripts/lime_face_perturbation.py
```

Output:

```text
Using device: cpu

Loading FaceNet model...
Model loaded successfully.

Loading LFW pairs...
Dataset loaded successfully.

Done.

Report saved to:
outputs/lime_face_perturbation/perturbation_report.txt
```

Results:

```text
Pair 0
Ground Truth: 1

forehead: 0.1507
left_eye: 0.1241
nose: 0.0069
mouth: 0.0058
right_eye: 0.0000


Pair 1
Ground Truth: 1

left_eye: 0.1656
forehead: 0.0703
nose: 0.0059
mouth: 0.0050
right_eye: 0.0000


Pair 2
Ground Truth: 1

left_eye: 0.2616
forehead: 0.1224
nose: 0.0087
right_eye: 0.0000
mouth: -0.0010


Pair 3
Ground Truth: 1

left_eye: 0.0717
nose: 0.0519
forehead: 0.0411
mouth: 0.0057
right_eye: 0.0000
```

Main observations:

- Eye region has the strongest causal influence
- Forehead region is also highly important
- Mouth region contributes much less
- Nose contribution varies between examples
- Upper-face structure dominates identity encoding

---

# Final Conclusions

Main conclusions from the experiments:

- The model strongly depends on upper facial regions
- Eye structure is the most important identity feature
- Illumination changes destabilize embeddings
- Pose variation increases false negatives
- Facial expressions affect identity similarity
- The model is relatively robust to hair/background shortcuts
- Explainability methods help reveal hidden model behavior

The combination of:
- CNN activations
- Grad-CAM
- perturbation analysis

provides a much better understanding of how the face verification system makes decisions.