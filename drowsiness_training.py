# drowsiness_training.py

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hides INFO and WARNING
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout  # type: ignore

# -----------------------------
# 1️⃣ Dataset setup
# -----------------------------
dataset_path = r"C:\Users\Darshan\OneDrive\Desktop\mainnnn projecttt\master_dataset"
classes = ["awake", "Closed_Eyes", "Drowsy", "no_yawn", "Non_Drowsy", "Open_Eyes", "sleepy", "yawn"]

# List all filenames per class
file_dict = {}
for cls in classes:
    class_path = os.path.join(dataset_path, cls)
    files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    file_dict[cls] = files
    print(f"{cls}: {len(files)} images")
    print(f"Example files: {files[:5]}")  # first 5 filenames

# -----------------------------
# 2️⃣ Train / Validation split
# -----------------------------
train_files = {}
val_files = {}

for cls in classes:
    train, val = train_test_split(file_dict[cls], test_size=0.2, random_state=42)
    train_files[cls] = train
    val_files[cls] = val
    print(f"{cls} - Train: {len(train)}, Val: {len(val)}")

# Create DataFrames for generators
train_data = []
val_data = []

for cls in classes:
    for f in train_files[cls]:
        train_data.append([os.path.join(dataset_path, cls, f), cls])
    for f in val_files[cls]:
        val_data.append([os.path.join(dataset_path, cls, f), cls])

train_df = pd.DataFrame(train_data, columns=["filename", "class"])
val_df = pd.DataFrame(val_data, columns=["filename", "class"])

# -----------------------------
# 3️⃣ ImageDataGenerators
# -----------------------------
datagen = ImageDataGenerator(rescale=1./255)

train_generator = datagen.flow_from_dataframe(
    train_df,
    x_col="filename",
    y_col="class",
    target_size=(64,64),
    class_mode="categorical",
    shuffle=True,
    batch_size=32
)

val_generator = datagen.flow_from_dataframe(
    val_df,
    x_col="filename",
    y_col="class",
    target_size=(64,64),
    class_mode="categorical",
    shuffle=False,
    batch_size=32
)

# -----------------------------
# 4️⃣ CNN Model Definition
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(classes), activation='softmax')  # 3 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------------
# 5️⃣ Train the model
# -----------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20
)

# -----------------------------
# 6️⃣ Save the trained model
# -----------------------------
model.save(r"C:\Users\Darshan\OneDrive\Desktop\mainnnn projecttt\drowsiness_cnn_model.h5")
print("Model saved successfully!")
