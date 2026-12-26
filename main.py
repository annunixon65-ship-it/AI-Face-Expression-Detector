
import cv2
import numpy as np
import tensorflow as tf
from collections import deque

# =====================================
# FACIAL EXPRESSION DETECTOR
# =====================================

MODEL_PATH = "models/emotion_model_best.h5"

EMOTIONS = [
    "Angry",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

IMG_SIZE = 48

# Load trained CNN model
print("Loading emotion detection model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")

# Load OpenCV face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    raise RuntimeError("Face detector could not load!")

# Open webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError(
        "Webcam not detected. Check camera connection."
    )

print("Webcam started!")
print("Press Q to quit.")

# Prediction smoothing
prediction_history = deque(maxlen=5)

# =====================================
# MAIN LOOP
# =====================================

while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read webcam frame.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # Convert to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:

        # Extract face
        face = gray[y:y+h, x:x+w]

        # Resize to CNN input size
        face = cv2.resize(
            face,
            (IMG_SIZE, IMG_SIZE)
        )

        # Normalize image
        face = face.astype("float32") / 255.0

        # Reshape for CNN
        face = np.reshape(
            face,
            (1, IMG_SIZE, IMG_SIZE, 1)
        )

        # Predict emotion
        predictions = model.predict(
            face,
            verbose=0
        )[0]

        prediction_history.append(predictions)

        # Average recent predictions
        avg_prediction = np.mean(
            prediction_history,
            axis=0
        )

        emotion_index = np.argmax(avg_prediction)

        emotion = EMOTIONS[emotion_index]

        confidence = float(
            avg_prediction[emotion_index] * 100
        )

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display emotion
        label = f"{emotion}: {confidence:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, y-12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Display emotion on screen
        cv2.putText(
            frame,
            "Detected: " + emotion,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

    # Show webcam
    cv2.imshow(
        "Facial Expression Detector",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================
# RELEASE RESOURCES
# =====================================

camera.release()
cv2.destroyAllWindows()

print("Emotion detector stopped.")
