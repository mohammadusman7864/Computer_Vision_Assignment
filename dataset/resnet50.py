import os
import time
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense, Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report


# ============================================
# CONFIGURATION
# ============================================
IMG_SIZE = 224   # ResNet50 default input size
BATCH_SIZE = 32
EPOCHS = 15      # transfer learning needs fewer epochs

train_dir = "dataset_split/train"
val_dir   = "dataset_split/val"
test_dir  = "dataset_split/test"


# ============================================
# DATA LOADING
# ============================================
train_gen = ImageDataGenerator(
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.3],
    preprocessing_function=tf.keras.applications.resnet.preprocess_input
)

test_gen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.resnet.preprocess_input
)

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_data = test_gen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

num_classes = train_data.num_classes
class_names = list(train_data.class_indices.keys())


# ============================================
# BUILD RESNET50 MODEL (TRANSFER LEARNING)
# ============================================
def build_resnet50(classes):

    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Freeze ResNet layers (faster training)
    for layer in base.layers:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    return model


model = build_resnet50(num_classes)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================
# TRAINING
# ============================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

model.save("ResNet50_model.h5")
print("Model saved as ResNet50_model.h5")


# ============================================
# SAVE ACCURACY PLOT IMAGE
# ============================================
plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("ResNet50 Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("resnet50_accuracy.png")
print("Saved resnet50_accuracy.png")


# ============================================
# TEST EVALUATION
# ============================================
test_data.reset()
start = time.time()
y_prob = model.predict(test_data, verbose=1)
elapsed = time.time() - start

y_pred = np.argmax(y_prob, axis=1)
y_true = test_data.classes

test_accuracy = np.mean(y_pred == y_true)
processing_ms = (elapsed / test_data.n) * 1000
fps = test_data.n / elapsed

print(f"Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Processing time per image: {processing_ms:.2f} ms")
print(f"FPS: {fps:.2f}")


# ============================================
# MODEL SIZE (MB)
# ============================================
params = model.count_params()
model_mb = params * 4 / (1024**2)

print(f"Parameters: {params}")
print(f"Model size: {model_mb:.3f} MB")


# ============================================
# SAVE TABLE RESULTS
# ============================================
df = pd.DataFrame([{
    "Model": "ResNet50",
    "Type": "T",  # Transfer learning
    "Accuracy_%": test_accuracy * 100,
    "Processing_ms": processing_ms,
    "FPS": fps,
    "Params": params,
    "Model_MB": model_mb
}])

df.to_csv("ResNet50_results.csv", index=False)
print("\nSaved ResNet50_results.csv")
print(df)
