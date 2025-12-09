import os
import time
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.layers import (
    Input, Conv2D, DepthwiseConv2D, BatchNormalization,
    GlobalAveragePooling2D, Dense, Add, ReLU
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ==========================================
# CONFIG
# ==========================================
IMG_SIZE = 180        # even smaller input
BATCH_SIZE = 32
EPOCHS = 20

train_dir = "dataset_split/train"
val_dir   = "dataset_split/val"
test_dir  = "dataset_split/test"


# ==========================================
# LOAD DATA
# ==========================================
train_gen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    rescale=1.0/255.0
)

test_gen = ImageDataGenerator(rescale=1.0/255.0)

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


# ==========================================
# LIGHTWEIGHT MODEL (<150k params)
# ==========================================
def LightNet(input_shape=(IMG_SIZE, IMG_SIZE, 3), classes=2):

    def dw_block(x, filters):
        shortcut = x

        x = DepthwiseConv2D(3, padding="same")(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)

        x = Conv2D(filters, 1, padding="same")(x)
        x = BatchNormalization()(x)

        if shortcut.shape[-1] != filters:
            shortcut = Conv2D(filters, 1, padding="same")(shortcut)

        x = Add()([x, shortcut])
        x = ReLU()(x)
        return x

    inputs = Input(input_shape)

    x = Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = BatchNormalization()(x)

    x = dw_block(x, 32)
    x = dw_block(x, 64)
    x = dw_block(x, 128)

    x = GlobalAveragePooling2D()(x)
    x = Dense(64, activation='relu')(x)
    outputs = Dense(classes, activation="softmax")(x)

    return Model(inputs, outputs, name="LightNet")


model = LightNet(classes=num_classes)
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ==========================================
# TRAIN
# ==========================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)


# ========= SAVE MODEL ===========
model.save("LightNet_model.h5")
print("Model saved as LightNet_model.h5")


# ==========================================
# SAVE ACCURACY PLOT IMAGE
# ==========================================
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_plot.png")
print("Accuracy plot saved as accuracy_plot.png")


# ==========================================
# TEST PERFORMANCE (FPS + Accuracy)
# ==========================================
test_data.reset()

# Time inference
start = time.time()
y_prob = model.predict(test_data, verbose=1)
elapsed = time.time() - start

n_images = test_data.n
fps = n_images / elapsed
processing_ms = (elapsed / n_images) * 1000

y_pred = np.argmax(y_prob, axis=1)
y_true = test_data.classes

test_acc = np.mean(y_pred == y_true)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"FPS: {fps:.2f}")
print(f"Processing Time per Image: {processing_ms:.3f} ms")


# ==========================================
# MODEL SIZE
# ==========================================
params = model.count_params()
model_size_mb = params * 4 / (1024**2)

print(f"Params: {params}")
print(f"Model size: {model_size_mb:.4f} MB")


# ==========================================
# SAVE RESULTS TABLE
# ==========================================
df = pd.DataFrame([{
    "Model": "LightNet",
    "Accuracy": test_acc*100,
    "Processing_ms": processing_ms,
    "FPS": fps,
    "Params": params,
    "Model_MB": model_size_mb
}])

df.to_csv("LightNet_results.csv", index=False)
print("Saved LightNet_results.csv")
print(df)
