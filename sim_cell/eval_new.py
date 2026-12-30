import glob, os, sys
import numpy as np
import tensorflow as tf

ROOT = os.path.expanduser("~/smart_factory_kitting/train_tf")
model = tf.keras.models.load_model(os.path.join(ROOT, "shape_classifier.keras"))
names = open(os.path.join(ROOT, "class_names.txt")).read().split()
total = correct = 0
for true in names:
    files = sorted(glob.glob(os.path.join(sys.argv[1], true, "rgb_*.png")))
    x = np.stack([tf.image.resize(tf.keras.utils.img_to_array(tf.keras.utils.load_img(f)), (128, 128)) for f in files])
    pred = model(x, training=False).numpy().argmax(1)
    ok = int((pred == names.index(true)).sum())
    print(true, f"{ok}/{len(files)}", {n: int((pred == i).sum()) for i, n in enumerate(names)})
    total += len(files); correct += ok
print("total", f"{correct}/{total}", round(correct / total, 3))
