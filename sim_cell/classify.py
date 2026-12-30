import os, sys
import numpy as np
import tensorflow as tf

ROOT = os.path.expanduser("~/smart_factory_kitting/train_tf")
BIN = {"bar": 0, "cube": 1, "sphere": 2}

model = tf.keras.models.load_model(os.path.join(ROOT, "shape_classifier.keras"))
names = open(os.path.join(ROOT, "class_names.txt")).read().split()
img = tf.keras.utils.img_to_array(tf.keras.utils.load_img(sys.argv[1]))
x = tf.image.resize(img, (128, 128))[None]
p = model(x, training=False).numpy()[0]
name = names[int(np.argmax(p))]
print(f"true={sys.argv[2]} pred={name} conf={p.max():.3f}", file=sys.stderr)
print(BIN[name])
