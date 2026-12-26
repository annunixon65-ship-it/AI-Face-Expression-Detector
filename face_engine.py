
import sys
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from pathlib import Path
from collections import deque


class FaceEngine:

    def __init__(self, model_path=None):

        # Find model location
        if model_path is None:

            if getattr(sys, "frozen", False):
                base_dir = Path(sys._MEIPASS)
            else:
                base_dir = Path(__file__).resolve().parent

            model_path = base_dir / "models" / "emotion_model_best.h5"

        model_path = Path(model_path)

        # Check model file
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        # Load trained CNN model
        self.model = tf.keras.models.load_model(
            str(model_path),
            compile=False
        )

        print("[OK] Trained emotion model loaded.")

        # Emotion classes
        self.emotions = [
            "Angry",
            "Fear",
            "Happy",
            "Neutral",
            "Sad",
            "Surprise"
        ]

        # MediaPipe face detection
        self.mp_face = mp.solutions.face_detection

        self.detector = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )

        self.histories = {}

    def process(self, frame):

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.detector.process(rgb)

        faces = []

        if results.detections:

            for face_id, detection in enumerate(results.detections):

                box = detection.location_data.relative_bounding_box

                x = max(0, int(box.xmin * width))
                y = max(0, int(box.ymin * height))

                w = int(box.width * width)
                h = int(box.height * height)

                x2 = min(width, x + w)
                y2 = min(height, y + h)

                if x2 <= x or y2 <= y:
                    continue

                face = frame[y:y2, x:x2]

                if face.size == 0:
                    continue

                gray = cv2.cvtColor(
                    face,
                    cv2.COLOR_BGR2GRAY
                )

                gray = cv2.resize(gray, (48, 48))

                image = gray.astype("float32") / 255.0

                image = np.reshape(
                    image,
                    (1, 48, 48, 1)
                )

                prediction = self.model.predict(
                    image,
                    verbose=0
                )[0]

                if face_id not in self.histories:
                    self.histories[face_id] = deque(maxlen=5)

                self.histories[face_id].append(prediction)

                probabilities = np.mean(
                    self.histories[face_id],
                    axis=0
                )

                emotion_index = int(np.argmax(probabilities))

                emotion = self.emotions[emotion_index]

                confidence = float(
                    probabilities[emotion_index]
                ) * 100

                faces.append({
                    "id": face_id + 1,
                    "box": (x, y, x2, y2),
                    "emotion": emotion,
                    "confidence": confidence,
                    "probabilities": probabilities
                })

        return faces

    def close(self):
        self.detector.close()
