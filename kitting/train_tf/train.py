import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "train_tf")
SIZE = (128, 128)
BATCH = 32

kw = dict(validation_split=0.2, seed=42, image_size=SIZE, batch_size=BATCH, label_mode="int")
train_ds = tf.keras.utils.image_dataset_from_directory(DATA, subset="training", **kw)
val_ds = tf.keras.utils.image_dataset_from_directory(DATA, subset="validation", **kw)
class_names = train_ds.class_names
print("classes:", class_names)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

def block(f):
    return [layers.Conv2D(f, 3, padding="same", activation="relu"),
            layers.Conv2D(f, 3, padding="same", activation="relu"),
            layers.MaxPooling2D()]

model = models.Sequential(
    [layers.Input((*SIZE, 3)),
     layers.Rescaling(1 / 255.0),
     layers.LayerNormalization(axis=[1, 2, 3], center=False, scale=False),
     layers.RandomFlip("horizontal_and_vertical"),
     layers.RandomRotation(0.25)]
    + block(16) + block(32) + block(64)
    + [layers.GlobalMaxPooling2D(), layers.Dense(64, activation="relu"),
       layers.Dropout(0.2), layers.Dense(len(class_names), activation="softmax")]
)
model.compile(optimizer=tf.keras.optimizers.Adam(5e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=40, verbose=2)

def evaluate(ds):
    yt, yp = [], []
    for x, y in ds:
        yt.append(y.numpy())
        yp.append(np.argmax(model(x, training=False).numpy(), axis=1))
    return np.concatenate(yt), np.concatenate(yp)

for name, ds in [("train", train_ds), ("val", val_ds)]:
    yt, yp = evaluate(ds)
    cm = tf.math.confusion_matrix(yt, yp, num_classes=len(class_names)).numpy()
    print(name, "acc", round(float((yt == yp).mean()), 3))
    for cn, row in zip(class_names, cm):
        print(f"  {cn:>7}", row)

with open(os.path.join(OUT, "class_names.txt"), "w") as f:
    f.write("\n".join(class_names))
model.save(os.path.join(OUT, "shape_classifier.keras"))
print("saved")
