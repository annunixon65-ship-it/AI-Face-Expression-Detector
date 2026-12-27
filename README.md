AI Face Expression Detector

A real-time facial expression analysis system built using Python, Convolutional Neural Networks (CNN), TensorFlow, OpenCV, and MediaPipe. The application combines facial expression classification with facial landmark tracking to provide live visual feedback through an interactive desktop interface.

Overview

The AI Face Expression Detector is a computer vision-based application designed to analyze facial expressions and selected facial movements through a live webcam feed.

The system uses a trained CNN model to classify detected facial expressions into six categories. Alongside expression classification, it uses MediaPipe Face Mesh to track facial landmarks, estimate head direction, and count eye blinks.

The application presents the processed information through a desktop GUI, displaying the live camera feed along with relevant facial analysis metrics.

Key Features

- Real-Time Facial Expression Classification: Identifies six facial expression categories: Angry, Fear, Happy, Neutral, Sad, and Surprise.
- CNN-Based Classification: Uses a trained Convolutional Neural Network to classify facial image inputs.
- Multi-Face Detection: Supports processing multiple detected faces, with the tracking engine configured for up to five faces.
- Facial Landmark Tracking: Uses MediaPipe Face Mesh to identify and track facial landmarks.
- Eye Blink Detection: Calculates the Eye Aspect Ratio (EAR) to estimate and count eye blinks.
- Head Direction Estimation: Estimates whether the detected face is oriented Left, Right, or Center.
- Confidence Display: Displays the model's confidence score for the predicted expression.
- Prediction Smoothing: Uses a rolling history of predictions to reduce frame-to-frame fluctuations.
- Interactive Desktop Interface: Provides a dedicated interface with live camera preview and facial analysis metrics.
- Live Processing FPS: Displays the approximate processing frame rate.
- Visual Face Scanner: Includes animated scanning rings and visual overlays around detected faces.

Technologies Used

Technology| Purpose
Python| Core programming language
TensorFlow / Keras| CNN model development, training and inference
OpenCV| Webcam access, image processing and face detection
MediaPipe| Face detection and facial landmark tracking
NumPy| Numerical operations and image preprocessing
CustomTkinter| Desktop graphical user interface
Pillow (PIL)| Image handling for GUI display
Matplotlib| Supporting visualization dependency

System Architecture

The application is divided into separate modules to organize model training, expression classification, facial tracking and graphical interface operations.

1. Model Training — "train_model.py"

This module is responsible for training the facial expression classification model.

Training configuration:

- Input image size: 48 × 48 pixels.
- Image format: Grayscale.
- Batch size: 64.
- Maximum training epochs: 30.
- Optimizer: Adam.
- Loss function: Sparse Categorical Crossentropy.
- Evaluation metric: Accuracy.

CNN architecture:

The model uses a sequential CNN architecture consisting of:

1. Input layer accepting 48 × 48 grayscale images.
2. Three convolutional layers with 32, 64 and 128 filters respectively.
3. Batch normalization layers.
4. Max-pooling layers for spatial dimensionality reduction.
5. Flatten layer.
6. Fully connected Dense layer with 256 neurons.
7. Dropout layer with a rate of 0.5.
8. Softmax output layer with six classification categories.

Training optimization:

- Image augmentation includes rotation, zoom, horizontal flipping and width/height shifting.
- Early Stopping monitors validation loss and restores the best weights.
- Model Checkpoint saves the best-performing model based on validation accuracy.

The trained models are saved in the "models/" directory.

2. Facial Expression Classification — "face_engine.py"

This module handles facial expression classification using the trained CNN model.

Processing workflow:

1. Receives frames from the webcam.
2. Converts the frame into RGB format for MediaPipe face detection.
3. Detects faces and extracts their bounding boxes.
4. Extracts the corresponding facial regions.
5. Converts the face images into grayscale.
6. Resizes the images to 48 × 48 pixels.
7. Normalizes pixel values between 0 and 1.
8. Passes the processed images to the trained CNN model.
9. Obtains class probabilities for the six expression categories.
10. Applies rolling prediction averaging to produce a more stable classification.

The module returns the detected face information, predicted expression, confidence score and class probabilities.

3. Facial Tracking — "tracking_engine.py"

This module uses MediaPipe Face Mesh to analyze facial landmarks and estimate selected facial movements.

Functionalities:

- Detects facial landmarks using MediaPipe Face Mesh.
- Calculates bounding boxes around detected faces.
- Computes Eye Aspect Ratio (EAR) using predefined eye landmark coordinates.
- Estimates eye closure and maintains blink counts.
- Determines approximate head direction using the relative position of the nose and eyes.
- Returns tracking information for further processing by the application.

The tracking engine is configured to process up to five faces.

Head direction categories:

- Left
- Right
- Center

4. Main Application — "gui_app.py"

This module integrates the facial expression engine and tracking engine into an interactive desktop application.

It uses CustomTkinter to provide a dark-themed graphical interface.

Interface components:

- Live Camera Feed: Displays the real-time webcam stream.
- Detected Emotion: Displays the currently classified facial expression.
- Confidence: Shows the prediction confidence percentage.
- Blink Count: Displays the estimated number of eye blinks.
- Head Direction: Displays the estimated direction of the face.
- Processing FPS: Displays the current processing frame rate.
- Camera Controls: Includes Start Camera, Stop Camera and Exit controls.

Additional implementation details:

- Uses threading to handle webcam processing separately from GUI updates.
- Uses a queue to transfer processed frame data to the interface.
- Uses Intersection over Union (IoU) to match face detections from the expression and tracking engines.
- Adds animated scanner rings and visual overlays around detected faces.

5. Standalone Detection — "main.py"

This module provides a separate webcam-based facial expression detection pipeline.

Unlike the GUI implementation, this script uses OpenCV's Haar Cascade frontal-face detector for face detection.

It loads the trained CNN model, captures webcam frames, extracts and preprocesses facial regions, predicts expression categories and displays the results through OpenCV.

It also applies prediction smoothing and provides a keyboard-based exit control.

Project Structure

AI-Face-Expression-Detector/
│
├── models/
│   └── emotion_model_best.h5
│
├── face_engine.py
│
├── tracking_engine.py
│
├── train_model.py
│
├── main.py
│
├── gui_app.py
│
├── requirements.txt
│
├── .gitignore
│
└── .gitattributes

Module descriptions:

File| Description
"train_model.py"| Trains and saves the CNN-based expression classification model.
"face_engine.py"| Handles face detection, preprocessing and expression classification.
"tracking_engine.py"| Handles facial landmark tracking, blink counting and head direction estimation.
"gui_app.py"| Integrates the engines into the desktop graphical application.
"main.py"| Provides a standalone OpenCV-based expression detection pipeline.
"models/"| Stores the trained model files.
"requirements.txt"| Lists the project's Python dependencies.

Installation and Setup

Prerequisites

- Python installed on your system.
- A working webcam.
- Git.
- Required Python libraries.

1. Clone the Repository

git clone https://github.com/annunixon65-ship-it/AI-Face-Expression-Detector.git

2. Navigate to the Project Directory

cd AI-Face-Expression-Detector

3. Create a Virtual Environment (Recommended)

python -m venv venv

Activate the environment:

Windows:

venv\Scripts\activate

Linux / macOS:

source venv/bin/activate

4. Install Dependencies

pip install -r requirements.txt

The application also requires the following packages, which should be included in the dependency list if they are not already installed:

pip install mediapipe customtkinter pillow

5. Verify the Trained Model

Ensure the trained model file is available at:

models/emotion_model_best.h5

The application uses this model for facial expression classification.

6. Run the Application

To launch the graphical desktop application:

python gui_app.py

To run the standalone OpenCV detection pipeline:

python main.py

Training the Model

To train the CNN model from scratch, organize the dataset in the following directory structure:

dataset/
│
├── train/
│   ├── angry/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
│
└── test/
    ├── angry/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/

Each category directory should contain the corresponding facial expression images.

Run the training script:

python train_model.py

After training, the script generates:

models/
├── emotion_model_best.h5
└── emotion_model.h5

The best checkpoint is used by the application's expression classification engine.

Note: The dataset directory is a training prerequisite and is not listed among the repository's tracked files.

How the Application Works

The overall processing pipeline can be summarized as follows:

        Webcam Input
              |
              v
        Frame Capture
              |
              v
         Face Detection
              |
       +------+------+
       |             |
       v             v
 Expression       Facial
 Classification   Tracking
       |             |
       v             v
   CNN Model      Face Mesh
       |             |
       v             +----------------+
 Predicted          |                |
 Expression         v                v
       |        Blink Count     Head Direction
       |             |                |
       +-------------+----------------+
                     |
                     v
              Data Integration
                     |
                     v
              Desktop GUI
                     |
                     v
          Live Facial Analysis

Limitations

- Expression classification depends on the quality of the trained model and the input images.
- Lighting conditions, camera quality, face orientation and partial facial obstruction may affect predictions.
- The displayed confidence score represents the model's prediction probability and does not guarantee classification correctness.
- Facial expression categories should not be interpreted as definitive indicators of a person's actual emotional or psychological state.
- Blink counting and head direction estimation are approximate and may vary with camera positioning and tracking conditions.
- The application requires a working webcam and compatible system dependencies.

Future Improvements

Potential areas for further development include:

- Improving classification accuracy through additional training and model evaluation.
- Enhancing robustness under different lighting conditions and facial orientations.
- Improving face association across consecutive frames.
- Adding detailed performance evaluation and classification reports.
- Extending the analytics dashboard with historical processing information.
- Improving deployment and cross-platform compatibility.

Project Information

Project Name: AI Face Expression Detector

Project Type: Academic Minor Project

Domain: Artificial Intelligence, Machine Learning and Computer Vision

Primary Language: Python

Repository: "AI-Face-Expression-Detector" (https://github.com/annunixon65-ship-it/AI-Face-Expression-Detector)

---

This project demonstrates the integration of deep learning, computer vision, facial landmark analysis and desktop application development into a real-time facial analysis system.
