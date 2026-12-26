
import cv2
import mediapipe as mp
import numpy as np


class FaceTracker:

    def __init__(self):

        self.mp_face_mesh = mp.solutions.face_mesh

        self.mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.blink_counts = {}
        self.closed_frames = {}

        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def calculate_ear(self, landmarks, eye_points):

        p = np.array([
            [landmarks[i].x, landmarks[i].y]
            for i in eye_points
        ])

        vertical_1 = np.linalg.norm(p[1] - p[5])
        vertical_2 = np.linalg.norm(p[2] - p[4])
        horizontal = np.linalg.norm(p[0] - p[3])

        if horizontal == 0:
            return 0

        return (
            vertical_1 + vertical_2
        ) / (2.0 * horizontal)

    def get_head_direction(self, landmarks):

        nose = landmarks[1]
        left_eye = landmarks[33]
        right_eye = landmarks[263]

        eye_center = (
            left_eye.x + right_eye.x
        ) / 2

        eye_distance = abs(
            right_eye.x - left_eye.x
        )

        if eye_distance == 0:
            return "Center"

        relative_position = (
            nose.x - eye_center
        ) / eye_distance

        if relative_position < -0.12:
            return "Left"

        elif relative_position > 0.12:
            return "Right"

        return "Center"

    def process(self, frame):

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.mesh.process(rgb)

        faces = []

        if results.multi_face_landmarks:

            for face_id, face in enumerate(
                results.multi_face_landmarks
            ):

                landmarks = face.landmark

                xs = [p.x for p in landmarks]
                ys = [p.y for p in landmarks]

                x1 = max(0, int(min(xs) * width))
                y1 = max(0, int(min(ys) * height))

                x2 = min(width, int(max(xs) * width))
                y2 = min(height, int(max(ys) * height))

                if x2 <= x1 or y2 <= y1:
                    continue

                left_ear = self.calculate_ear(
                    landmarks,
                    self.LEFT_EYE
                )

                right_ear = self.calculate_ear(
                    landmarks,
                    self.RIGHT_EYE
                )

                ear = (left_ear + right_ear) / 2

                if face_id not in self.blink_counts:
                    self.blink_counts[face_id] = 0
                    self.closed_frames[face_id] = 0

                if ear < 0.21:
                    self.closed_frames[face_id] += 1

                elif ear > 0.24:

                    if self.closed_frames[face_id] >= 2:
                        self.blink_counts[face_id] += 1

                    self.closed_frames[face_id] = 0

                head_direction = self.get_head_direction(
                    landmarks
                )

                faces.append({
                    "id": face_id + 1,
                    "box": (x1, y1, x2, y2),
                    "blink_count": self.blink_counts[face_id],
                    "head_direction": head_direction,
                    "ear": ear
                })

        return faces

    def close(self):

        self.mesh.close()
