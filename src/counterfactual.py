# counterfactual_keras.py
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
MODEL_PATH = "../models/dr_model.keras"   # <- use your .keras model
LAST_CONV_LAYER = "conv2d_7"             # last conv layer in your Sequential model
HEALTHY_IMG_PATH = "../data/aptos/train_images/ffd97f8cd5aa.png"

# =========================
# UTILS
# =========================
def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(pooled_grads * conv_outputs, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8
    return heatmap.numpy()

def overlay_heatmap(img, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    overlayed = cv2.addWeighted(img, 1-alpha, heatmap, alpha, 0)
    return overlayed

def add_counterfactual_spots(img, heatmap, num_spots=50):
    overlay = img.copy()
    h, w, _ = overlay.shape
    heat_flat = heatmap.flatten()
    heat_flat /= heat_flat.max() + 1e-8

    # choose top locations proportional to heatmap intensity
    indices = np.argsort(-heat_flat)[:num_spots]
    ys, xs = np.unravel_index(indices, (h, w))

    for (x, y) in zip(xs, ys):
        if np.random.rand() < 0.7:
            cv2.circle(overlay, (x, y), radius=2, color=(0,0,255), thickness=-1)  # microaneurysm
        else:
            cv2.circle(overlay, (x, y), radius=3, color=(255,255,255), thickness=-1) # cotton wool
    return overlay

# =========================
# MAIN
# =========================
print("Loading .keras model...")
model = load_model(MODEL_PATH)
print("Model loaded.")

print("Loading healthy image...")
img = cv2.imread(HEALTHY_IMG_PATH)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print("Using image:", HEALTHY_IMG_PATH)

# Preprocess
img_input = preprocess(img_rgb)

# Original prediction
preds = model.predict(img_input)
pred_label = np.argmax(preds)
decode = {0:"No DR",1:"Mild",2:"Moderate",3:"Severe",4:"Proliferative DR"}
print("Original prediction:", decode[pred_label], "Confidence:", preds[0][pred_label])

# Grad-CAM for target class (e.g., Mild DR)
target_class = 1
heatmap = make_gradcam_heatmap(img_input, model, LAST_CONV_LAYER, pred_index=target_class)

# Overlay Grad-CAM
overlayed = overlay_heatmap(img_rgb, heatmap, alpha=0.5)

# Generate counterfactual
cf_img = add_counterfactual_spots(img_rgb, heatmap, num_spots=60)

# Counterfactual prediction
cf_input = preprocess(cf_img)
cf_preds = model.predict(cf_input)
cf_label = np.argmax(cf_preds)
print("Counterfactual prediction:", decode[cf_label], "Confidence:", cf_preds[0][cf_label])

# =========================
# PLOT RESULTS
# =========================
plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(img_rgb)
plt.title(f"Original: {decode[pred_label]}")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(overlayed)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(cf_img)
plt.title(f"Counterfactual: {decode[cf_label]}")
plt.axis("off")

plt.show()
