import os
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.optimizers import Adam

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
DATASET_DIR = "crop_images"
MODEL_PATH = "crop_image_model.h5"

data = []
labels = []
class_names = sorted(os.listdir(DATASET_DIR))

print("Classes:", class_names)

for idx, crop in enumerate(class_names):
    crop_folder = os.path.join(DATASET_DIR, crop)

    for img_name in os.listdir(crop_folder):
        img_path = os.path.join(crop_folder, img_name)

        try:
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            data.append(img)
            labels.append(idx)
        except:
            print("Skipping:", img_path)

data = np.array(data)
labels = np.array(labels)

data = preprocess_input(data)
labels = to_categorical(labels, num_classes=len(class_names))

X_train, X_val, y_train, y_val = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(len(class_names), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

model.save(MODEL_PATH)
print(f"\n✅ Model saved as {MODEL_PATH}")