# Responsible Face AI

This project was developed for the course "Artificial Intelligence Confiavel e Responsavel".

The goal of the project is to study explainability in face recognition systems using deep learning. The project focuses on understanding how a face verification model makes decisions and which facial regions influence those decisions the most.

The work was developed using the Labeled Faces in the Wild (LFW) dataset together with a pretrained FaceNet model.

---

# Project Goals

The main goals of the project are:

- Build a face verification pipeline using FaceNet
- Analyze correct and incorrect predictions
- Study false positives and false negatives
- Visualize CNN internal activations
- Apply Grad-CAM explainability
- Apply LIME-style perturbation analysis
- Discuss the system from a Responsible AI perspective

---

# Project Structure

```text
responsible-face-ai/
|
|- .github/
|- notes/
|  |- notes.md
|  |- screenshots/
|
|- outputs/
|  |- classification_results/
|  |- cnn_activation_analysis/
|  |- cnn_activation_clean/
|  |- gradcam_analysis/
|  |- lime_face_perturbation/
|  |- metrics/
|  |- pair_visualization/
|  |- similarity_analysis/
|
|- scripts/
|  |- visualize_lfw_pairs.py
|  |- face_verification.py
|  |- analyze_similarity_distribution.py
|  |- cnn_activation_analysis.py
|  |- cnn_activation_clean.py
|  |- gradcam_face_analysis.py
|  |- lime_face_perturbation.py
|
|- requirements.txt
|- README.md
|- .gitignore
```

---

# Technologies Used

- Python
- PyTorch
- FaceNet
- OpenCV
- Scikit-learn
- Matplotlib
- NumPy
- LFW Dataset

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd responsible-face-ai
```

Create the virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment.

Linux / macOS / WSL:

```bash
source venv/bin/activate
```

Windows PowerShell:

```bash
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Dataset

This project uses the Labeled Faces in the Wild (LFW) dataset.

The dataset is automatically downloaded through scikit-learn when the scripts are executed for the first time.

---

# Scripts

## 1. Pair Visualization

Creates visual examples of same-person and different-person image pairs.

```bash
python scripts/visualize_lfw_pairs.py
```

Outputs:

```text
outputs/pair_visualization/
```

---

## 2. Face Verification

Runs the FaceNet verification pipeline and separates predictions into:

- True Positives
- True Negatives
- False Positives
- False Negatives

Also computes evaluation metrics.

```bash
python scripts/face_verification.py
```

Outputs:

```text
outputs/classification_results/
outputs/metrics/
```

---

## 3. Similarity Distribution Analysis

Analyzes cosine similarity distributions between same-person and different-person pairs.

```bash
python scripts/analyze_similarity_distribution.py
```

Outputs:

```text
outputs/similarity_analysis/
```

---

## 4. CNN Activation Analysis

Visualizes internal CNN feature maps and activations.

```bash
python scripts/cnn_activation_clean.py
```

Outputs:

```text
outputs/cnn_activation_clean/
```

---

## 5. Grad-CAM Explainability

Generates Grad-CAM heatmaps to visualize the facial regions used by the model.

```bash
python scripts/gradcam_face_analysis.py
```

Outputs:

```text
outputs/gradcam_analysis/
```

---

## 6. LIME-style Perturbation Analysis

Masks facial regions and measures similarity score changes.

```bash
python scripts/lime_face_perturbation.py
```

Outputs:

```text
outputs/lime_face_perturbation/
```

---

# Main Findings

Some important observations from the experiments:

- The model relies heavily on the eye region
- Upper facial structure strongly influences predictions
- Illumination changes affect similarity scores
- Pose variation can produce false negatives
- Facial expressions influence embeddings
- The model is relatively robust to background and hair shortcuts
- False positives usually happen between faces with similar eye and nose geometry

---

# Responsible AI Discussion

This project highlights several important Responsible AI concerns in facial recognition systems:

- Sensitivity to lighting conditions
- Sensitivity to pose variation
- Dependence on specific facial regions
- Instability under expression changes
- Difficulty generalizing under real-world visual variation

Explainability methods such as Grad-CAM and perturbation analysis help understand why the model fails and which facial regions influence predictions the most.

---

# Future Improvements

Possible future improvements include:

- MediaPipe facial landmark segmentation
- Better semantic facial regions
- More robust augmentation strategies
- Evaluation on additional datasets
- Adversarial robustness analysis
- Fairness analysis across demographic groups

---

# Author

Joao Tiago Mendonca
Tiago Valente

Course: Artificial Intelligence Confiavel e Responsavel