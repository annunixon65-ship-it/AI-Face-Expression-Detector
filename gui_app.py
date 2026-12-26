

import customtkinter as ctk
import cv2
import threading
import queue
import time
import math

from PIL import Image

from face_engine import FaceEngine
from tracking_engine import FaceTracker


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ==========================================
# FACE MATCHING
# ==========================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def match_faces(tracking_faces, emotion_faces):

    matches = []

    for track_face in tracking_faces:

        best_match = None
        best_iou = 0

        for emotion_face in emotion_faces:

            score = calculate_iou(
                track_face["box"],
                emotion_face["box"]
            )

            if score > best_iou:
                best_iou = score
                best_match = emotion_face

        if best_match is not None and best_iou > 0.05:
            matches.append((track_face, best_match))

    return matches


# ==========================================
# HOLOGRAPHIC ROTATING FACE SCANNER
# ==========================================


def draw_scanner_rings(frame, box, frame_count):

    x1, y1, x2, y2 = map(int, box)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    face_w = max(40, x2 - x1)
    face_h = max(40, y2 - y1)

    base_radius = int(max(face_w, face_h) * 0.78)

    rotation = (frame_count * 2.5) % 360

    cyan = (255, 210, 65)
    blue = (255, 110, 35)
    orange = (40, 165, 255)
    white = (225, 245, 255)

    # ----------------------------------
    # GLOW LAYER
    # ----------------------------------

    glow = frame.copy()

    # Soft outer halo
    cv2.circle(
        glow,
        (cx, cy),
        base_radius + 24,
        cyan,
        8,
        cv2.LINE_AA
    )

    cv2.addWeighted(
        glow,
        0.10,
        frame,
        0.90,
        0,
        frame
    )

    # ----------------------------------
    # STATIC CONCENTRIC RINGS
    # ----------------------------------

    cv2.circle(
        frame,
        (cx, cy),
        base_radius,
        cyan,
        1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (cx, cy),
        base_radius + 12,
        blue,
        1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (cx, cy),
        base_radius + 24,
        cyan,
        1,
        cv2.LINE_AA
    )

    # ----------------------------------
    # ROTATING ENERGY ARCS
    # ----------------------------------

    arc_settings = [
        (base_radius, cyan, rotation, 105),
        (base_radius + 12, orange, -rotation * 1.4, 75),
        (base_radius + 24, cyan, rotation * 0.65, 125),
        (base_radius - 10, white, -rotation * 0.8, 35)
    ]

    arc_glow = frame.copy()

    for radius, color, angle, length in arc_settings:

        cv2.ellipse(
            arc_glow,
            (cx, cy),
            (radius, radius),
            0,
            angle,
            angle + length,
            color,
            8,
            cv2.LINE_AA
        )

    cv2.addWeighted(
        arc_glow,
        0.22,
        frame,
        0.78,
        0,
        frame
    )

    for radius, color, angle, length in arc_settings:

        cv2.ellipse(
            frame,
            (cx, cy),
            (radius, radius),
            0,
            angle,
            angle + length,
            color,
            2,
            cv2.LINE_AA
        )

    # ----------------------------------
    # OUTER TECHNICAL TICKS
    # ----------------------------------

    outer_radius = base_radius + 24

    for i in range(72):

        angle = math.radians(
            rotation + i * 5
        )

        if i % 6 == 0:
            tick_length = 11
            thickness = 2
            color = cyan
        elif i % 3 == 0:
            tick_length = 6
            thickness = 1
            color = blue
        else:
            tick_length = 3
            thickness = 1
            color = (100, 130, 145)

        start_x = int(
            cx + math.cos(angle) * (outer_radius - tick_length)
        )

        start_y = int(
            cy + math.sin(angle) * (outer_radius - tick_length)
        )

        end_x = int(
            cx + math.cos(angle) * outer_radius
        )

        end_y = int(
            cy + math.sin(angle) * outer_radius
        )

        cv2.line(
            frame,
            (start_x, start_y),
            (end_x, end_y),
            color,
            thickness,
            cv2.LINE_AA
        )

    # ----------------------------------
    # ROTATING SCANNER MARKERS
    # ----------------------------------

    for i in range(4):

        angle = math.radians(
            rotation * 1.5 + i * 90
        )

        marker_radius = base_radius + 24

        px = int(
            cx + math.cos(angle) * marker_radius
        )

        py = int(
            cy + math.sin(angle) * marker_radius
        )

        cv2.circle(
            frame,
            (px, py),
            5,
            cyan,
            1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            (px, py),
            2,
            white,
            -1,
            cv2.LINE_AA
        )

    # ----------------------------------
    # SMALL ROTATING INNER INDICATORS
    # ----------------------------------

    for i in range(3):

        angle = math.radians(
            -rotation + i * 120
        )

        r = base_radius - 10

        px = int(cx + math.cos(angle) * r)
        py = int(cy + math.sin(angle) * r)

        cv2.circle(
            frame,
            (px, py),
            2,
            orange,
            -1,
            cv2.LINE_AA
        )


# ==========================================
# MAIN GUI
# ==========================================

class FaceAnalysisGUI(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("AI Face Analysis System")
        self.geometry("1400x850")
        self.minsize(1100, 700)

        self.configure(fg_color="#10151D")

        self.running = False
        self.worker_active = False

        self.stop_event = None
        self.camera_thread = None

        self.data_queue = queue.Queue(maxsize=1)
        self.camera_image = None
       

        self.protocol("WM_DELETE_WINDOW", self.exit_app)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # ==================================
        # HEADER
        # ==================================

        self.header = ctk.CTkFrame(
            self,
            height=75,
            corner_radius=12,
            fg_color="#19232F"
        )

        self.header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=18,
            pady=(18, 10)
        )

        self.header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.header,
            text="AI FACE ANALYSIS",
            font=("Segoe UI", 25, "bold"),
            text_color="#EAF2FA"
        ).grid(
            row=0,
            column=0,
            padx=25,
            pady=18,
            sticky="w"
        )

        self.status = ctk.CTkLabel(
            self.header,
            text="● SYSTEM READY",
            font=("Segoe UI", 13, "bold"),
            text_color="#42DFA0"
        )

        self.status.grid(
            row=0,
            column=1,
            padx=25
        )

        # ==================================
        # MAIN CONTENT
        # ==================================

        self.content = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        self.content.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=18,
            pady=10
        )

        # Original two-panel layout
        self.content.grid_columnconfigure(0, weight=3)
        self.content.grid_columnconfigure(1, weight=1, minsize=300)
        self.content.grid_rowconfigure(0, weight=1)

        # ==================================
        # CAMERA PANEL
        # ==================================

        self.camera_panel = ctk.CTkFrame(
            self.content,
            fg_color="#19232F",
            corner_radius=14
        )

        self.camera_panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        self.camera_panel.grid_columnconfigure(0, weight=1)
        self.camera_panel.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            self.camera_panel,
            text="LIVE CAMERA FEED",
            font=("Segoe UI", 17, "bold")
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=20,
            pady=18
        )

        self.camera_view = ctk.CTkLabel(
            self.camera_panel,
            text="CAMERA PREVIEW\n\nCamera will appear here",
            font=("Segoe UI", 22),
            text_color="#8293A6",
            fg_color="#0C121A",
            corner_radius=10
        )

        self.camera_view.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=20,
            pady=(0, 20)
        )

        # ==================================
        # ANALYTICS PANEL
        # ==================================

        self.analytics = ctk.CTkFrame(
            self.content,
            fg_color="#19232F",
            corner_radius=14,
            width=310
        )

        self.analytics.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

        self.analytics.grid_propagate(False)

        ctk.CTkLabel(
            self.analytics,
            text="FACE ANALYTICS",
            font=("Segoe UI", 18, "bold")
        ).pack(
            anchor="w",
            padx=18,
            pady=(20, 25)
        )

        self.emotion_label = self.add_metric(
            "DETECTED EMOTION",
            "Waiting..."
        )

        self.confidence_label = self.add_metric(
            "CONFIDENCE",
            "--"
        )

        self.blink_label = self.add_metric(
            "BLINK COUNT",
            "0"
        )

        self.head_label = self.add_metric(
            "HEAD DIRECTION",
            "--"
        )

        self.fps_label = self.add_metric(
            "PROCESSING FPS",
            "--"
        )

        # ==================================
        # BOTTOM CONTROLS
        # ==================================

        self.controls = ctk.CTkFrame(
            self,
            fg_color="#19232F",
            corner_radius=12,
            height=85
        )

        self.controls.grid(
            row=2,
            column=0,
            sticky="ew",
            padx=18,
            pady=(10, 18)
        )

        self.start_button = ctk.CTkButton(
            self.controls,
            text="START CAMERA",
            width=160,
            height=42,
            command=self.start_camera
        )

        self.start_button.pack(
            side="left",
            padx=20,
            pady=18
        )

        self.stop_button = ctk.CTkButton(
            self.controls,
            text="STOP CAMERA",
            width=160,
            height=42,
            fg_color="#9B3945",
            hover_color="#762B35",
            command=self.stop_camera,
            state="disabled"
        )

        self.stop_button.pack(
            side="left",
            padx=10,
            pady=18
        )

        ctk.CTkButton(
            self.controls,
            text="EXIT",
            width=120,
            height=42,
            fg_color="#394858",
            hover_color="#293746",
            command=self.exit_app
        ).pack(
            side="right",
            padx=20,
            pady=18
        )

    # ======================================
    # ANALYTICS METRIC CREATOR
    # ======================================

    def add_metric(self, title, value):

        ctk.CTkLabel(
            self.analytics,
            text=title,
            font=("Segoe UI", 11, "bold"),
            text_color="#8293A6"
        ).pack(
            anchor="w",
            padx=18,
            pady=(8, 2)
        )

        label = ctk.CTkLabel(
            self.analytics,
            text=value,
            font=("Segoe UI", 20, "bold"),
            text_color="#EAF2FA"
        )

        label.pack(
            anchor="w",
            padx=18,
            pady=(0, 10)
        )

        return label

    # ======================================
    # START CAMERA
    # ======================================

    def start_camera(self):

        if self.worker_active:
            return

        self.running = True
        self.worker_active = True

        self.stop_event = threading.Event()

        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")

        self.status.configure(
            text="● STARTING CAMERA",
            text_color="#F5C542"
        )

        self.camera_thread = threading.Thread(
            target=self.camera_worker,
            daemon=True
        )

        self.camera_thread.start()

        self.after(16, self.update_gui)

    # ======================================
    # QUEUE DATA
    # ======================================

    def send_data(self, data):

        try:
            self.data_queue.put_nowait(data)

        except queue.Full:

            try:
                self.data_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.data_queue.put_nowait(data)
            except queue.Full:
                pass

    # ======================================
    # CAMERA WORKER
    # ======================================

    def camera_worker(self):

        cap = None
        tracker = None
        emotion_engine = None

        try:

            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                raise RuntimeError("Camera could not be opened")

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            tracker = FaceTracker()
            emotion_engine = FaceEngine()

            self.send_data({
                "status": "● CAMERA RUNNING",
                "color": "#42DFA0"
            })

            frame_count = 0
            emotion_faces = []

            previous_time = time.time()
            fps = 0

            while not self.stop_event.is_set():

                ret, frame = cap.read()

                if not ret:
                    continue

                frame_count += 1

                # Face tracking
                tracking_faces = tracker.process(frame)

                # Emotion detection every 3 frames
                if frame_count % 3 == 0:
                    emotion_faces = emotion_engine.process(frame)

                matches = match_faces(
                    tracking_faces,
                    emotion_faces
                )

                # Draw only rotating rings around detected faces
                for track_face, emotion_face in matches:

                    draw_scanner_rings(
                        frame,
                        track_face["box"],
                        frame_count
                    )

                # Analytics
                metrics = {
                    "emotion": "No face detected",
                    "confidence": "--",
                    "blink": "0",
                    "head": "--"
                }

                if matches:

                    track_face, emotion_face = matches[0]

                    metrics = {
                        "emotion": str(emotion_face["emotion"]), 
                        "confidence": f'{emotion_face["confidence"]:.1f}%',
                        "blink": str(track_face["blink_count"]),
                        "head": str(track_face["head_direction"])
                    }
                    
                # FPS
                now = time.time()
                elapsed = now - previous_time

                if elapsed > 0:
                    fps = 1 / elapsed

                previous_time = now

                metrics["fps"] = f"{fps:.1f}"

                # Convert camera frame to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                self.send_data({
                    "frame": rgb_frame,
                    "metrics": metrics
                })

        except Exception as error:

            self.send_data({
                "error": str(error)
            })

        finally:

            if cap is not None:
                cap.release()

            if tracker is not None:
                tracker.close()

            if emotion_engine is not None:
                emotion_engine.close()

            self.send_data({
                "finished": True
            })

    # ======================================
    # UPDATE GUI
    # ======================================

    def update_gui(self):

        if not self.winfo_exists():
            return

        latest_data = None

        while True:

            try:
                latest_data = self.data_queue.get_nowait()

            except queue.Empty:
                break

        if latest_data is not None:

            if "status" in latest_data:

                self.status.configure(
                    text=latest_data["status"],
                    text_color=latest_data["color"]
                )

            if "error" in latest_data:

                self.status.configure(
                    text="● CAMERA ERROR",
                    text_color="#FF6262"
                )

                self.emotion_label.configure(
                    text=latest_data["error"]
                )

            # Camera preview
            if "frame" in latest_data:

                frame = latest_data["frame"]

                image = Image.fromarray(frame)

                width = max(
                    300,
                    self.camera_view.winfo_width()
                )

                height = max(
                    250,
                    self.camera_view.winfo_height()
                )

                # Preserve camera aspect ratio
                image.thumbnail(
                    (width, height),
                    Image.Resampling.LANCZOS
                )

                self.camera_image = ctk.CTkImage(
                    light_image=image,
                    dark_image=image,
                    size=image.size
                )

                self.camera_view.configure(
                    image=self.camera_image,
                    text=""
                )

                # Update analytics panel
                metrics = latest_data["metrics"]

                self.emotion_label.configure(
                    text=metrics["emotion"]
                )

                self.confidence_label.configure(
                    text=metrics["confidence"]
                )

                self.blink_label.configure(
                    text=metrics["blink"]
                )

                self.head_label.configure(
                    text=metrics["head"]
                )

                self.fps_label.configure(
                    text=metrics["fps"]
                )

            if "finished" in latest_data:

                self.running = False
                self.worker_active = False

                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")

                if self.status.cget("text") != "● CAMERA ERROR":

                    self.status.configure(
                        text="● SYSTEM READY",
                        text_color="#42DFA0"
                    )

                return

        # Keep checking queue while worker is stopping
        if self.worker_active:
            self.after(30, self.update_gui)

    # ======================================
    # STOP CAMERA
    # ======================================

    def stop_camera(self):

        if not self.worker_active:
            return

        self.running = False
        self.stop_event.set()

        self.stop_button.configure(state="disabled")

        self.status.configure(
            text="● STOPPING CAMERA",
            text_color="#F5C542"
        )

    # ======================================
    # EXIT APPLICATION
    # ======================================

    def exit_app(self):

        self.running = False

        if self.stop_event is not None:
            self.stop_event.set()

        self.destroy()


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app = FaceAnalysisGUI()
    app.mainloop()


