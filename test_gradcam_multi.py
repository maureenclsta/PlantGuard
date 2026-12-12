import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from backend.services.prediction_service import get_predictor
from backend.services.gradcam import generate_gradcam

ROOT = Path(__file__).resolve().parent
TEST_CSV = ROOT / "dataset" / "splits" / "test.csv"

SELECTED_CLASSES = [
    "grape_anthracnose",
    "grape_healthy",
    "groundnut_healthy",
    "guava_healthy",
    "soyabean_healthy",
    "grape_guignardia_bidwellii",
    "groundnut_cercospora_arachidicola"
]

SAMPLES_PER_CLASS = 2
OUTPUT_DIR = ROOT / "results" / "gradcam_validation"

predictor = get_predictor()

df = pd.read_csv(TEST_CSV)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loaded test dataset:", len(df))
print("Selected classes:", SELECTED_CLASSES)

summary = []

for class_name in SELECTED_CLASSES:
    class_df = df[df["class_name"] == class_name]

    if class_df.empty:
        print(f"[WARNING] Class not found: {class_name}")
        continue

    samples = class_df.head(SAMPLES_PER_CLASS)

    for sample_number, (_, sample) in enumerate(
        samples.iterrows(), start=1
    ):

        image_path = ROOT / sample["path"]

        if not image_path.exists():
            print("[WARNING] Image not found:", image_path)
            continue

        original_image = Image.open(image_path).convert("RGB")

        result = generate_gradcam(
            predictor,
            original_image
        )

        predicted_class = predictor.idx_to_class[
            result["predicted_idx"]
        ]

        confidence = result["confidence"]

        heatmap_array = (
            np.array(result["heatmap"]).astype(np.float32) / 255.0
        )

        colored_array = plt.colormaps["jet"](
            heatmap_array
        )[:, :, :3]

        colored_array = (
            colored_array * 255
        ).astype(np.uint8)

        colored_heatmap = Image.fromarray(colored_array)

        overlay = Image.blend(
            result["input_image"],
            colored_heatmap,
            alpha=0.35
        )

        class_output = OUTPUT_DIR / class_name
        class_output.mkdir(parents=True, exist_ok=True)
        prefix = f"sample_{sample_number}"

        result["input_image"].save(
            class_output / f"{prefix}_input.png"
        )

        result["heatmap"].save(
            class_output / f"{prefix}_heatmap.png"
        )

        overlay.save(
            class_output / f"{prefix}_overlay.png"
        )

        summary.append({
            "actual_class": class_name,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "correct": predicted_class == class_name,
            "image_path": str(image_path)
        })

        print("\n------------------------------")
        print("Actual:", class_name)
        print("Predicted:", predicted_class)
        print("Confidence:", f"{confidence:.4f}")
        print("Correct:", predicted_class == class_name)
        print("Saved:", class_output)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "summary.csv",
    index=False
)

print("GRAD-CAM VALIDATION COMPLETED")
print(summary_df.to_string(index=False))
print("\nResults saved to:", OUTPUT_DIR)