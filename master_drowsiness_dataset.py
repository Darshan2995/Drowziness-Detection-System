# master_drowsiness_dataset.py
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hides INFO and WARNING

import zipfile
import random
from glob import glob
from pathlib import Path

import cv2
import numpy as np
from kaggle.api.kaggle_api_extended import KaggleApi # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore



# -----------------------------
# Step 0: Configure paths
# -----------------------------
BASE_DIR = Path("master_dataset")
DATASETS = {
    "MRL Eye Dataset": "akashshingha850/mrl-eye-dataset",
    "CEW": "akshitmadan/eyes-open-or-closed",
    "Yawning": "davidvazquezcic/yawn-dataset",
    "DDD": "ismailnasri20/driver-drowsiness-dataset-ddd",
    "nthuddd2": "banudeep/nthuddd2"
}

CATEGORIES = ["eye_open", "eye_closed", "yawning", "not_yawning"]

# -----------------------------
# Step 1: Download and extract Kaggle datasets
# -----------------------------
api = KaggleApi()
api.authenticate()

for name, kaggle_path in DATASETS.items():
    dataset_path = BASE_DIR / name.replace(" ", "_")
    dataset_path.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name}...")
    api.dataset_download_files(kaggle_path, path=dataset_path, unzip=True)

# -----------------------------
# Step 2: Image preprocessing
# -----------------------------
IMG_SIZE = 224

# Augmentation setup
datagen = ImageDataGenerator(
    rotation_range=15,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

def preprocess_and_save(src_folder, dest_folder, label):
    dest_path = BASE_DIR / dest_folder / label
    dest_path.mkdir(parents=True, exist_ok=True)

    for img_file in glob(str(src_folder) + '/**/*.*', recursive=True):
        try:
            img = cv2.imread(img_file)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img_norm = img / 255.0  # normalize

            # save original
            save_path = dest_path / f"{Path(img_file).stem}.jpg"
            cv2.imwrite(str(save_path), cv2.cvtColor((img_norm*255).astype(np.uint8), cv2.COLOR_RGB2BGR))

            # generate 2 augmented images per original
            img_aug = img.reshape((1,) + img.shape)
            for i, batch in enumerate(datagen.flow(img_aug, batch_size=1)):
                aug_img = batch[0]
                save_aug_path = dest_path / f"{Path(img_file).stem}_aug{i}.jpg"
                cv2.imwrite(str(save_aug_path), cv2.cvtColor((aug_img*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                if i >= 1:
                    break

        except Exception as e:
            print(f"Error processing {img_file}: {e}")

# -----------------------------
# Step 3: Combine datasets
# -----------------------------
# Map source folders to master labels
dataset_label_mapping = {
    "MRL_Eye_Dataset": {"open": "eye_open", "closed": "eye_closed"},
    "CEW": {"Open": "eye_open", "Closed": "eye_closed"},
    "Yawning": {"Yawn": "yawning", "No_Yawn": "not_yawning"},
    "DDD": {"Open": "eye_open", "Closed": "eye_closed", "Yawning": "yawning"},
    "nthuddd2": {"Yawn": "yawning", "No_Yawn": "not_yawning"}
}

for dataset_folder, label_map in dataset_label_mapping.items():
    src = BASE_DIR / dataset_folder
    for orig_label, master_label in label_map.items():
        preprocess_and_save(src / orig_label, "master_dataset", master_label)

print("Master dataset creation complete!")
