# DR-XAI: Explainable Diabetic Retinopathy Diagnosis

DR-XAI is an explainable AI framework for **Diabetic Retinopathy (DR) classification and interpretation** using deep learning.  
It integrates **Grad-CAM, LIME, and SHAP** to visualize and compare how a trained CNN model makes clinical decisions from retinal fundus images.

The goal of this project is not only to predict DR stages, but also to provide **transparent, interpretable, and clinically meaningful explanations** for each prediction.

---

## 🚀 Features

- ✅ CNN-based DR classification (No DR → Proliferative DR)
- ✅ Grad-CAM visualization for spatial attention
- ✅ LIME superpixel-based explanations
- ✅ SHAP pixel-attribution maps
- ✅ Side-by-side comparison of GradCAM vs LIME vs SHAP
- ✅ Confidence-aware prediction plots
- ✅ Automatic saving of all visual outputs

---

## 📸 Example Outputs

<p align="center">
<h3>Gradcam Results</h3>
  <img src="results/gradcam_visualization.png" width="800"/>
  <img src="results/gradcam_detailed.png" width="800"/>
<h3>LIME Results</h3>
  <img src="results/lime_explanation.png" width="800"/>
<h3>SHAP Results</h3>
  <img src="results/shap_explanation.png" width="800"/>
<h3>Comparison</h3>
  <img src="results/comparison_gradcam_lime_shap.png" width="800"/>

</p>

---
## 🧠 Motivation

Deep learning models often behave like black boxes in medical imaging.  
In clinical settings, trust and interpretability are crucial.

DR-XAI aims to:
- Highlight retinal regions responsible for diagnosis.
- Compare multiple explainability methods.
- Support clinical reasoning for Diabetic Retinopathy screening.
- Enable research on explainable medical AI in low-resource settings.

---

## ⚙️ Requirements

pip install tensorflow opencv-python numpy pandas matplotlib lime shap scikit-image

---

## ▶️ How to Run

1. Run the notebook file to generate dr_model.keras 

2. Place the trained model in:
models/dr_model.h5

3. Place APTOS dataset in:
data/aptos/

4. Run the pipeline:

python gradcam.py

All visual results will be saved to the outputs/ directory.

---

## 🔍 Explainability Methods

Grad-CAM – Gradient-based localization that highlights important convolutional regions.  
LIME – Perturbation-based superpixel explanation showing positive contributing regions.  
SHAP – Game-theoretic pixel attribution measuring feature importance.

---

## 🧪 Classes

0 – No DR  
1 – Mild  
2 – Moderate  
3 – Severe  
4 – Proliferative DR  

---

## ⚠️ Disclaimer

This project is for research and educational purposes only and is not intended for direct clinical diagnosis.

---

## 👨‍💻 Author

Developed by Maliha Tabassum
