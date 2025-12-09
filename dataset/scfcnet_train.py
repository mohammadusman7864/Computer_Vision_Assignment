import os
import time
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.layers import (
    Input, DepthwiseConv2D, Conv2D, BatchNormalization,
    ReLU, MaxPooling2D, GlobalAveragePooling2D
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# =======================================
# CONFIG
# =======================================
IMG_SIZE = 240
BATCH_SIZE = 32
EPOCHS = 15

train_dir = "dataset_split/train"
val_dir   = "dataset_split/val"
test_dir  = "dataset_split/test"


# =======================================
# DATA LOADERS
# =======================================
train_gen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.4],
    rescale=1./255
)

test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    train_dir, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode="categorical"
)

val_data = test_gen.flow_from_directory(
    val_dir, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    test_dir, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode="categorical",
    shuffle=False
)

num_classes = train_data.num_classes
class_names = list(train_data.class_indices.keys())


# =======================================
# SCFCNet MODEL (Paper Style)
# Separable Convs + Fully Convolutional Output
# =======================================
def SCFCNet(input_shape=(IMG_SIZE, IMG_SIZE, 3), classes=2):

    def sep_conv_block(x, filters):
        x = DepthwiseConv2D(3, padding="same")(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)

        x = Conv2D(filters, 1, padding="same")(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        return x

    inputs = Input(shape=input_shape)

    # FIRST BLOCK (5×5 conv)
    x = Conv2D(16, (5, 5), padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2, 2)(x)

    # SEPARABLE CONV BLOCKS
    x = sep_conv_block(x, 32)
    x = MaxPooling2D(2, 2)(x)

    x = sep_conv_block(x, 64)
    x = MaxPooling2D(2, 2)(x)

    x = sep_conv_block(x, 128)
    x = MaxPooling2D(2, 2)(x)

    # FULLY CONVOLUTIONAL CLASSIFIER (NO Dense)
    x = Conv2D(128, 3, padding="same", activation="relu")(x)
    x = BatchNormalization()(x)

    # LAST CONV → class logits
    x = Conv2D(classes, 1, padding="same")(x)

    # GAP → softmax
    x = GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Activation("softmax")(x)

    return Model(inputs, outputs, name="SCFCNet")


model = SCFCNet(classes=num_classes)
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# =======================================
# TRAINING
# =======================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

model.save("SCFCNet_model.h5")
print("Saved: SCFCNet_model.h5")


# =======================================
# SAVE ACCURACY PLOT
# =======================================
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("SCFCNet Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("scfcnet_accuracy.png")
print("Saved: scfcnet_accuracy.png")


# =======================================
# TEST EVALUATION
# =======================================
print("\nTesting...")
test_data.reset()
start = time.time()
y_prob = model.predict(test_data, verbose=1)
elapsed = time.time() - start

y_pred = np.argmax(y_prob, axis=1)
y_true = test_data.classes

# FPS + processing time
fps = test_data.n / elapsed
processing_ms = (elapsed / test_data.n) * 1000

test_acc = np.mean(y_true == y_pred)

print(f"Accuracy: {test_acc*100:.2f}%")
print(f"FPS: {fps:.2f}")
print(f"Processing per image: {processing_ms:.3f} ms")


# =======================================
# MODEL SIZE
# =======================================
params = model.count_params()
model_mb = params * 4 / (1024**2)
print(f"Parameters: {params}")
print(f"Model Size: {model_mb:.4f} MB")


# =======================================
# SAVE RESULTS TABLE
# =======================================
df = pd.DataFrame([{
    "Model": "SCFCNet",
    "Accuracy_%": test_acc * 100,
    "Processing_ms": processing_ms,
    "FPS": fps,
    "Parameters": params,
    "Model_MB": model_mb
}])

df.to_csv("SCFCNet_results.csv", index=False)
print("\nSaved: SCFCNet_results.csv")
print(df)
