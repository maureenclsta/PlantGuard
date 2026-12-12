import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from backend.services.prediction_service import get_predictor
from backend.services.gradcam import generate_gradcam

predictor = get_predictor()

df = pd.read_csv("dataset/splits/test.csv")
sample = df.iloc[0]

image_path = Path(sample["path"])

print("Image path:", image_path)
print("Actual class:", sample["class_name"])

original_image = Image.open(image_path).convert("RGB")
result = generate_gradcam(predictor, original_image)
predicted_class = predictor.idx_to_class[result["predicted_idx"]]

print("Predicted class:", predicted_class)
print("Confidence:", result["confidence"])

input_image = result["input_image"]
heatmap = result["heatmap"]

heatmap_array = np.array(heatmap).astype(np.float32) / 255.0

colored_heatmap = plt.colormaps["jet"](heatmap_array)[:, :, :3]
colored_heatmap = (colored_heatmap * 255).astype(np.uint8)
colored_heatmap = Image.fromarray(colored_heatmap)

overlay = Image.blend(
    input_image,
    colored_heatmap,
    alpha=0.35
)

original_image.save("gradcam_original.png")
input_image.save("gradcam_input.png")
heatmap.save("gradcam_test.png")
colored_heatmap.save("gradcam_colored.png")
overlay.save("gradcam_overlay.png")

print("All Grad-CAM visualizations saved successfully!")