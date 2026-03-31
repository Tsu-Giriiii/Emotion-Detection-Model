# Emotion Detection Model
# Emotion Detection using Computer Vision (CV Module)

## 📌 Overview
This project implements a **Computer Vision-based Emotion Detection Module** that analyzes facial expressions in images and extracts additional visual features such as **edge density** and **brightness**.

It uses the **FER (Facial Emotion Recognition)** library with MTCNN for face detection and provides structured outputs that can be integrated into a larger **multimodal (CV + NLP) emotion analysis pipeline**.

---

## 🚀 Features

- 🎭 **Facial Emotion Detection**
  - Detects emotions from faces using FER
  - Maps emotions to a standardized set:
    - joy, sadness, anger, fear, surprise

- 📊 **Confidence Scoring**
  - Outputs confidence for predicted emotion
  - Provides full emotion probability distribution

- 🧠 **Additional Visual Features**
  - Edge Density (via Canny Edge Detection)
  - Brightness (normalized grayscale intensity)

- 📁 **Stratified Sampling**
  - Samples dataset evenly across emotion classes

- 📈 **Insightful Visualizations**
  - Prediction distribution
  - Average confidence per class
  - Confidence distribution (boxplot)
  - Confusion matrix

---

## 🗂️ Dataset Structure

The dataset should be organized as:
Dataset/
└── Emotion_Detection/
└── test/
├── happy/
├── sad/
├── angry/
├── fear/
├── surprise/
└── ...

Each folder represents a **ground truth emotion class**.

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/emotion-cv-module.git
cd emotion-cv-module
```
### 2. Install dependencies
```bash
pip install opencv-python numpy matplotlib scikit-learn fer mtcnn
```
## ▶️ Usage

### Run the script:
```bash
python your_script_name.py
```

🧪 Pipeline Flow
1. Load dataset (class-wise folders)
2. Perform stratified sampling
3. For each image:
    Detect face emotion
    Compute confidence
    Extract features:
        edge density
        brightness
4. Store predictions

Generate visual analytics
📊 Output Visualizations
1. Prediction Distribution

Shows how often each emotion is predicted.

2. Average Confidence per Class

Indicates how confident the model is per emotion.

3. Confidence Boxplot

Displays spread and reliability of predictions.

4. Confusion Matrix

Compares true vs predicted labels.

📦 Output Format

Each image returns:

{
    "image_emotion": "joy",
    "emotion_confidence": 0.87,
    "emotion_distribution": {...},
    "edge_density": 0.12,
    "brightness": 0.65
}
⚠️ Notes
If no face is detected:
Emotion = "neutral"
Confidence = 0.0
Model performance depends on:
image quality
lighting conditions
face visibility
🔮 Future Enhancements
🔗 Integration with NLP module for multimodal analysis
⚖️ Confidence-weighted contradiction scoring
🎯 Real-time webcam emotion detection
📱 Deployment as a web app (Flask/Streamlit)
🧠 Use Case

This module is designed for:

Emotion-aware AI systems
Social media sentiment analysis (image-based)
Human-computer interaction research
Multimodal AI pipelines
👨‍💻 Author

Tsu-Giriiii


📜 License

This project is open-source and available under the MIT License.
