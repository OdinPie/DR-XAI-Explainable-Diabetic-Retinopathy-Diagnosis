import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap
import warnings
warnings.filterwarnings('ignore')

# =========================
# CONFIG
# =========================
BASE_PATH = "../data/aptos"
IMG_SIZE = 224
MODEL_PATH = "../models/dr_model.h5"

# =========================
# LOAD TRAINED MODEL
# =========================
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully")
model.summary()

# =========================
# LOAD TEST DATA
# =========================
df = pd.read_csv(f"{BASE_PATH}/train.csv")
df['filename'] = df['id_code'].astype(str) + ".png"

# Use a sample for visualization
test_df = df.sample(n=100, random_state=42).reset_index(drop=True)
decode = {0:"No DR", 1:"Mild", 2:"Moderate", 3:"Severe", 4:"Proliferative DR"}

# =========================
# GRADCAM FUNCTIONS
# =========================
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generate GradCAM heatmap for a given image - works with Sequential models
    """
    # Find the target conv layer
    target_layer = model.get_layer(last_conv_layer_name)
    
    # Create a new model that maps from input to target layer output
    last_conv_layer_idx = None
    for idx, layer in enumerate(model.layers):
        if layer.name == last_conv_layer_name:
            last_conv_layer_idx = idx
            break
    
    # Build submodel manually by applying layers sequentially
    with tf.GradientTape() as tape:
        # Forward pass through layers up to conv layer
        x = tf.cast(img_array, tf.float32)
        for i in range(last_conv_layer_idx + 1):
            x = model.layers[i](x)
        conv_output = x
        tape.watch(conv_output)
        
        # Continue through remaining layers
        for i in range(last_conv_layer_idx + 1, len(model.layers)):
            conv_output = model.layers[i](conv_output)
        preds = conv_output
        
        # Get the class channel
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Get the gradient of the predicted class with respect to conv output
    grads = tape.gradient(class_channel, x)
    
    # Global average pooling on gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Multiply each channel by its importance
    x = x[0]
    heatmap = x @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def overlay_gradcam(img, heatmap, alpha=0.5):
    """
    Overlay GradCAM heatmap on original image
    """
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Convert heatmap to RGB
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Superimpose
    superimposed = cv2.addWeighted(img, 1-alpha, heatmap_colored, alpha, 0)
    
    return superimposed

# =========================
# GET LAST CONV LAYER NAME
# =========================
# Find the last Conv2D layer in your custom model
last_conv_layer_name = None
for layer in reversed(model.layers):
    if 'conv' in layer.name.lower():
        last_conv_layer_name = layer.name
        break

print(f"✅ Using layer for GradCAM: {last_conv_layer_name}")

# =========================
# VISUALIZE GRADCAM
# =========================
num_samples = 12
fig, axes = plt.subplots(4, 6, figsize=(18, 12))
axes = axes.flatten()

for i in range(num_samples):
    test_idx = np.random.randint(0, len(test_df))
    image_id = test_df.loc[test_idx, "id_code"]
    img_path = os.path.join(BASE_PATH, "train_images", f"{image_id}.png")
    
    # Load and prepare image
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    img_array = img_rgb / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Get prediction
    preds = model.predict(img_array, verbose=0)
    pred_class = np.argmax(preds[0])
    pred_label = decode[pred_class]
    true_label = decode[int(test_df.loc[test_idx, "diagnosis"])]
    confidence = preds[0][pred_class] * 100
    
    # Generate GradCAM
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=pred_class)
    
    # Overlay GradCAM on image
    gradcam_overlay = overlay_gradcam(img_rgb, heatmap)
    
    # Plot original
    axes[i*2].imshow(img_rgb)
    axes[i*2].set_title(f"Original\nTrue: {true_label}", fontsize=8)
    axes[i*2].axis('off')
    
    # Plot GradCAM
    axes[i*2+1].imshow(gradcam_overlay)
    axes[i*2+1].set_title(f"GradCAM\nPred: {pred_label}\n({confidence:.1f}%)", fontsize=8)
    axes[i*2+1].axis('off')

plt.tight_layout()
plt.savefig("../outputs/gradcam_visualization.png", dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ GradCAM visualization complete!")
print(f"🔍 Red/yellow areas show regions that contributed MOST to the diagnosis")
print(f"📊 Images saved to: ../outputs/gradcam_visualization.png")

# =========================
# DETAILED SINGLE IMAGE ANALYSIS
# =========================
# Pick one image for detailed analysis
test_idx = np.random.randint(0, len(test_df))
image_id = test_df.loc[test_idx, "id_code"]
img_path = os.path.join(BASE_PATH, "train_images", f"{image_id}.png")

img = cv2.imread(img_path)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_array = img_rgb / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prediction
preds = model.predict(img_array, verbose=0)
pred_class = np.argmax(preds[0])
true_class = int(test_df.loc[test_idx, "diagnosis"])

# GradCAM
heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=pred_class)
gradcam_overlay = overlay_gradcam(img_rgb, heatmap)

# Detailed visualization
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# Original
axes[0].imshow(img_rgb)
axes[0].set_title(f"Original Image\nTrue: {decode[true_class]}", fontsize=11, weight='bold')
axes[0].axis('off')

# Heatmap only
axes[1].imshow(heatmap, cmap='jet')
axes[1].set_title("GradCAM Heatmap\n(Activation Map)", fontsize=11, weight='bold')
axes[1].axis('off')

# Overlay
axes[2].imshow(gradcam_overlay)
axes[2].set_title(f"GradCAM Overlay\nPred: {decode[pred_class]}", fontsize=11, weight='bold')
axes[2].axis('off')

# Class probabilities
axes[3].barh(list(decode.values()), preds[0], color=['green' if i==pred_class else 'gray' for i in range(5)])
axes[3].set_xlabel('Probability', fontsize=10)
axes[3].set_title('Class Predictions', fontsize=11, weight='bold')
axes[3].set_xlim([0, 1])

plt.tight_layout()
plt.savefig("../outputs/gradcam_detailed.png", dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Detailed GradCAM analysis complete!")
print(f"📌 The model focused on the highlighted retinal regions to make its decision")

# =========================
# LIME EXPLAINABILITY
# =========================
print("\n" + "="*50)
print("LIME EXPLAINABILITY")
print("="*50)

def predict_fn_lime(images):
    """Prediction function for LIME"""
    return model.predict(images, verbose=0)

# Initialize LIME explainer
explainer_lime = lime_image.LimeImageExplainer()

# LIME visualization for sample images
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for i in range(3):
    test_idx = np.random.randint(0, len(test_df))
    image_id = test_df.loc[test_idx, "id_code"]
    img_path = os.path.join(BASE_PATH, "train_images", f"{image_id}.png")
    
    # Load image
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_array = img_rgb / 255.0
    
    # Get prediction
    preds = model.predict(np.expand_dims(img_array, axis=0), verbose=0)
    pred_class = np.argmax(preds[0])
    true_class = int(test_df.loc[test_idx, "diagnosis"])
    
    # Generate LIME explanation
    explanation = explainer_lime.explain_instance(
        img_array,
        predict_fn_lime,
        top_labels=5,
        hide_color=0,
        num_samples=1000
    )
    
    # Get image and mask
    temp, mask = explanation.get_image_and_mask(
        pred_class,
        positive_only=True,
        num_features=10,
        hide_rest=False
    )
    
    # Plot original
    axes[i*4].imshow(img_rgb)
    axes[i*4].set_title(f"Original\nTrue: {decode[true_class]}", fontsize=9)
    axes[i*4].axis('off')
    
    # Plot LIME positive features
    axes[i*4+1].imshow(mark_boundaries(temp, mask))
    axes[i*4+1].set_title(f"LIME (Positive)\nPred: {decode[pred_class]}", fontsize=9)
    axes[i*4+1].axis('off')
    
    # Plot LIME heatmap
    axes[i*4+2].imshow(mask, cmap='hot')
    axes[i*4+2].set_title("LIME Heatmap", fontsize=9)
    axes[i*4+2].axis('off')
    
    # Class probabilities
    axes[i*4+3].barh(list(decode.values()), preds[0], 
                     color=['green' if j==pred_class else 'gray' for j in range(5)])
    axes[i*4+3].set_xlabel('Probability', fontsize=8)
    axes[i*4+3].set_title('Predictions', fontsize=9)
    axes[i*4+3].set_xlim([0, 1])

plt.tight_layout()
plt.savefig("../outputs/lime_explanation.png", dpi=150, bbox_inches='tight')
plt.show()

print("✅ LIME explanations generated!")

# =========================
# SHAP EXPLAINABILITY
# =========================
print("\n" + "="*50)
print("SHAP EXPLAINABILITY")
print("="*50)

# Prepare background dataset for SHAP (sample from training data)
background_samples = []
for i in range(50):  # Use 50 background samples
    idx = np.random.randint(0, len(test_df))
    img_id = test_df.loc[idx, "id_code"]
    img_p = os.path.join(BASE_PATH, "train_images", f"{img_id}.png")
    img = cv2.imread(img_p)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    background_samples.append(img)

background = np.array(background_samples)

# Initialize SHAP explainer
explainer_shap = shap.GradientExplainer(model, background)

# SHAP visualization for sample images
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for i in range(3):
    test_idx = np.random.randint(0, len(test_df))
    image_id = test_df.loc[test_idx, "id_code"]
    img_path = os.path.join(BASE_PATH, "train_images", f"{image_id}.png")
    
    # Load image
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_array = img_rgb / 255.0
    
    # Get prediction
    preds = model.predict(np.expand_dims(img_array, axis=0), verbose=0)
    pred_class = np.argmax(preds[0])
    true_class = int(test_df.loc[test_idx, "diagnosis"])
    
    # Calculate SHAP values
    shap_values = explainer_shap.shap_values(np.expand_dims(img_array, axis=0))
    
    # Get SHAP values for predicted class
    # shap_values can be a list or array, handle both cases
    if isinstance(shap_values, list):
        shap_vals = shap_values[pred_class][0]
    else:
        # For single output, take all values
        shap_vals = shap_values[0]
    
    # Aggregate SHAP values across channels
    shap_sum = np.abs(shap_vals).sum(axis=-1)
    
    # Normalize for visualization
    shap_normalized = (shap_sum - shap_sum.min()) / (shap_sum.max() - shap_sum.min() + 1e-10)
    
    # Plot original
    axes[i*4].imshow(img_rgb)
    axes[i*4].set_title(f"Original\nTrue: {decode[true_class]}", fontsize=9)
    axes[i*4].axis('off')
    
    # Plot SHAP heatmap
    axes[i*4+1].imshow(shap_normalized, cmap='hot')
    axes[i*4+1].set_title(f"SHAP Heatmap\nPred: {decode[pred_class]}", fontsize=9)
    axes[i*4+1].axis('off')
    
    # Overlay SHAP on image
    shap_heatmap_uint8 = np.uint8(255 * shap_normalized)
    shap_overlay = cv2.applyColorMap(shap_heatmap_uint8, cv2.COLORMAP_JET)
    shap_overlay = cv2.cvtColor(shap_overlay, cv2.COLOR_BGR2RGB)
    # Ensure same dtype for blending
    img_rgb_uint8 = np.uint8(img_rgb * 255) if img_rgb.dtype == np.float64 or img_rgb.dtype == np.float32 else img_rgb
    blended = cv2.addWeighted(img_rgb_uint8, 0.6, shap_overlay, 0.4, 0)
    axes[i*4+2].imshow(blended)
    axes[i*4+2].set_title("SHAP Overlay", fontsize=9)
    axes[i*4+2].axis('off')
    
    # Class probabilities
    axes[i*4+3].barh(list(decode.values()), preds[0],
                     color=['green' if j==pred_class else 'gray' for j in range(5)])
    axes[i*4+3].set_xlabel('Probability', fontsize=8)
    axes[i*4+3].set_title('Predictions', fontsize=9)
    axes[i*4+3].set_xlim([0, 1])

plt.tight_layout()
plt.savefig("../outputs/shap_explanation.png", dpi=150, bbox_inches='tight')
plt.show()

print("✅ SHAP explanations generated!")

# =========================
# COMPARISON: GradCAM vs LIME vs SHAP
# =========================
print("\n" + "="*50)
print("COMPARISON: GradCAM vs LIME vs SHAP")
print("="*50)

# Compare all three methods on same images
fig, axes = plt.subplots(3, 5, figsize=(20, 12))

for row in range(3):
    test_idx = np.random.randint(0, len(test_df))
    image_id = test_df.loc[test_idx, "id_code"]
    img_path = os.path.join(BASE_PATH, "train_images", f"{image_id}.png")
    
    # Load image
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_array = img_rgb / 255.0
    img_input = np.expand_dims(img_array, axis=0)
    
    # Get prediction
    preds = model.predict(img_input, verbose=0)
    pred_class = np.argmax(preds[0])
    true_class = int(test_df.loc[test_idx, "diagnosis"])
    confidence = preds[0][pred_class] * 100
    
    # 1. Original
    axes[row, 0].imshow(img_rgb)
    axes[row, 0].set_title(f"Original\nTrue: {decode[true_class]}\nPred: {decode[pred_class]} ({confidence:.1f}%)", 
                           fontsize=9, weight='bold')
    axes[row, 0].axis('off')
    
    # 2. GradCAM
    heatmap = make_gradcam_heatmap(img_input, model, last_conv_layer_name, pred_index=pred_class)
    gradcam_overlay = overlay_gradcam(img_rgb, heatmap)
    axes[row, 1].imshow(gradcam_overlay)
    axes[row, 1].set_title("GradCAM", fontsize=10, weight='bold')
    axes[row, 1].axis('off')
    
    # 3. LIME
    explanation_lime = explainer_lime.explain_instance(
        img_array, predict_fn_lime, top_labels=5, hide_color=0, num_samples=1000
    )
    temp, mask = explanation_lime.get_image_and_mask(
        pred_class, positive_only=True, num_features=10, hide_rest=False
    )
    axes[row, 2].imshow(mark_boundaries(temp, mask))
    axes[row, 2].set_title("LIME", fontsize=10, weight='bold')
    axes[row, 2].axis('off')
    
    # 4. SHAP
    shap_values = explainer_shap.shap_values(img_input)
    # Handle different shap_values structures
    if isinstance(shap_values, list):
        shap_vals = shap_values[pred_class][0]
    else:
        shap_vals = shap_values[0]
    
    shap_sum = np.abs(shap_vals).sum(axis=-1)
    shap_normalized = (shap_sum - shap_sum.min()) / (shap_sum.max() - shap_sum.min() + 1e-10)
    shap_heatmap_uint8 = np.uint8(255 * shap_normalized)
    shap_overlay_img = cv2.applyColorMap(shap_heatmap_uint8, cv2.COLORMAP_JET)
    shap_overlay_img = cv2.cvtColor(shap_overlay_img, cv2.COLOR_BGR2RGB)
    img_rgb_uint8 = np.uint8(img_rgb * 255) if img_rgb.dtype == np.float64 or img_rgb.dtype == np.float32 else img_rgb
    blended_shap = cv2.addWeighted(img_rgb_uint8, 0.6, shap_overlay_img, 0.4, 0)
    axes[row, 3].imshow(blended_shap)
    axes[row, 3].set_title("SHAP", fontsize=10, weight='bold')
    axes[row, 3].axis('off')
    
    # 5. Predictions
    axes[row, 4].barh(list(decode.values()), preds[0],
                      color=['green' if j==pred_class else 'gray' for j in range(5)])
    axes[row, 4].set_xlabel('Probability', fontsize=8)
    axes[row, 4].set_title('Class Probabilities', fontsize=9, weight='bold')
    axes[row, 4].set_xlim([0, 1])

plt.tight_layout()
plt.savefig("../outputs/comparison_gradcam_lime_shap.png", dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "="*50)
print("✅ ALL EXPLAINABILITY METHODS COMPLETE!")
print("="*50)
print("\n📊 Method Comparison:")
print("• GradCAM: Fast, gradient-based, highlights activation regions")
print("• LIME: Superpixel perturbation, interpretable regions")
print("• SHAP: Game-theory based, pixel importance attribution")
print("\n📁 Results saved to:")
print("  - ../outputs/gradcam_visualization.png")
print("  - ../outputs/gradcam_detailed.png")
print("  - ../outputs/lime_explanation.png")
print("  - ../outputs/shap_explanation.png")
print("  - ../outputs/comparison_gradcam_lime_shap.png")