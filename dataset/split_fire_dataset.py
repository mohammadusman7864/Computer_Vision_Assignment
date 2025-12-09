import os
import shutil
from sklearn.model_selection import train_test_split

SOURCE_DIR = "fire_dataset"
TARGET_DIR = "dataset_split"

classes = os.listdir(SOURCE_DIR)

for split in ["train", "val", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(TARGET_DIR, split, cls), exist_ok=True)

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(cls_path)

    train_imgs, test_imgs = train_test_split(images, test_size=0.2, random_state=42)
    train_imgs, val_imgs = train_test_split(train_imgs, test_size=0.2, random_state=42)

    for img in train_imgs:
        shutil.copy(os.path.join(cls_path, img), os.path.join(TARGET_DIR, "train", cls))

    for img in val_imgs:
        shutil.copy(os.path.join(cls_path, img), os.path.join(TARGET_DIR, "val", cls))

    for img in test_imgs:
        shutil.copy(os.path.join(cls_path, img), os.path.join(TARGET_DIR, "test", cls))

print("Dataset splitted successfully!")
