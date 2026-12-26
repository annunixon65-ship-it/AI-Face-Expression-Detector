
import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Project configuration
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 30

CLASS_NAMES = [
    "angry",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Create model directory
os.makedirs("models", exist_ok=True)

# Training data preprocessing
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

# Testing data preprocessing
test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

# Load training images
train_data = train_datagen.flow_from_directory(
    "dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    classes=CLASS_NAMES,
    class_mode="sparse"
)

# Load testing images
test_data = test_datagen.flow_from_directory(
    "dataset/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    classes=CLASS_NAMES,
    class_mode="sparse",
    shuffle=False
)

# CNN Model Architecture
model = models.Sequential([
    layers.Input(shape=(48, 48, 1)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(6, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Training callbacks
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    ),

    ModelCheckpoint(
    "models/emotion_model_best.h5",
    monitor="val_accuracy",
    save_best_only=True
)
]

# Start training
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Save trained model
model.save("models/emotion_model.h5")

print("\nTraining completed successfully!")
print("Model saved in models/emotion_model.h5")
