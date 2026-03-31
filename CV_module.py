import os
import cv2
import numpy as np
from fer.fer import FER
import random
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

class CVModule:
    def __init__(self):
        self.detector = FER(mtcnn=True)
        self.target_emotions = ["joy", "sadness", "anger", "fear", "surprise"]

    def get_face_emotion(self, image):
        results = self.detector.detect_emotions(image)

        if not results:
            return {k: 0 for k in self.target_emotions}, "neutral", 0.0

        emotions = results[0]["emotions"]

        mapping = {
            "joy": ["happy"],
            "sadness": ["sad"],
            "anger": ["angry"],
            "fear": ["fear"],
            "surprise": ["surprise"]
        }

        filtered = {}
        for target, sources in mapping.items():
            filtered[target] = sum(emotions.get(src, 0) for src in sources)

        total = sum(filtered.values())
        if total > 0:
            filtered = {k: v / total for k, v in filtered.items()}

        dominant = max(filtered, key=filtered.get)
        confidence = filtered[dominant]

        return filtered, dominant, confidence

    def get_edge_density(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return np.sum(edges > 0) / edges.size

    def get_brightness(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return np.mean(gray) / 255.0

    def analyze(self, image_path):
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Invalid image path")

        emotion_dist, dominant_emotion, emotion_conf = self.get_face_emotion(image)

        return {
            "image_emotion": dominant_emotion,
            "emotion_confidence": emotion_conf,
            "emotion_distribution": emotion_dist,
            "edge_density": self.get_edge_density(image),
            "brightness": self.get_brightness(image)
        }


# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    image_folder = r"Dataset\Emotion_Detection\test"
    sample_size = 60

    class_images = defaultdict(list)

    for label in os.listdir(image_folder):
        label_path = os.path.join(image_folder, label)
        if os.path.isdir(label_path):
            for img in os.listdir(label_path):
                class_images[label].append(os.path.join(label_path, img))

    # Stratified sampling
    num_classes = len(class_images)
    samples_per_class = sample_size // num_classes

    sampled_data = []
    for label, images in class_images.items():
        sampled = random.sample(images, min(samples_per_class, len(images)))
        for img_path in sampled:
            sampled_data.append((img_path, label))

    cv_module = CVModule()

    y_true, y_pred = [], []
    class_confidences = defaultdict(list)

    for img_path, true_label in sampled_data:
        result = cv_module.analyze(img_path)
        print(result)

        pred_label = result['image_emotion']
        confidence = result['emotion_confidence']

        y_true.append(true_label)
        y_pred.append(pred_label)
        class_confidences[pred_label].append(confidence)

    # ---------------------------
    # 1. Prediction Distribution
    # ---------------------------
    pred_counts = Counter(y_pred)

    plt.figure()
    plt.bar(pred_counts.keys(), pred_counts.values())
    plt.xlabel("Predicted Emotion")
    plt.ylabel("Count")
    plt.title("Prediction Distribution")
    plt.xticks(rotation=45)
    plt.show()

    # ---------------------------
    # 2. Average Confidence per Class
    # ---------------------------
    avg_conf = {k: sum(v)/len(v) for k, v in class_confidences.items()}

    plt.figure()
    plt.bar(avg_conf.keys(), avg_conf.values())
    plt.xlabel("Emotion Class")
    plt.ylabel("Average Confidence")
    plt.title("Average Confidence per Predicted Class")
    plt.xticks(rotation=45)
    plt.show()

    # ---------------------------
    # 3. Confidence Distribution (Boxplot)
    # ---------------------------
    plt.figure()
    plt.boxplot(class_confidences.values(), labels=class_confidences.keys())
    plt.xlabel("Emotion Class")
    plt.ylabel("Confidence Distribution")
    plt.title("Confidence Spread per Class")
    plt.xticks(rotation=45)
    plt.show()

    # ---------------------------
    # 4. Confusion Matrix
    # ---------------------------
    labels = list(class_images.keys())

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot()
    plt.title("Confusion Matrix")
    plt.show()
    
