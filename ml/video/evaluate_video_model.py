
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "video_test_dataset"
)

FRAME_DIR = (
    DATASET_DIR
    / "extracted_frames"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "image"
    / "models"
    / "efficientnet_b0_new10k_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "video_evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# 2. CONFIGURATION
# ============================================================

CLASS_NAMES = {
    0: "Fake",
    1: "Real"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 8

print("=" * 60)
print("VIDEO MODEL EVALUATION")
print("=" * 60)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 3. CHECK REQUIRED PATHS
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found:\n{MODEL_PATH}"
    )

if not FRAME_DIR.exists():
    raise FileNotFoundError(
        f"Extracted frames directory not found:\n{FRAME_DIR}"
    )


# ============================================================
# 4. IMAGE TRANSFORMATION
# ============================================================

# Same validation/inference transformation used during
# EfficientNet training.

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 5. LOAD EFFICIENTNET-B0
# ============================================================

print("\nLoading EfficientNet-B0...")

model = models.efficientnet_b0(
    weights=None
)

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(1280, 2)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        "Checkpoint epoch:",
        checkpoint.get("epoch", "Not available")
    )

    print(
        "Checkpoint validation F1:",
        checkpoint.get("val_f1", "Not available")
    )

else:

    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

print("EfficientNet-B0 loaded successfully.")


# ============================================================
# 6. PREDICT A BATCH OF FRAMES
# ============================================================

def predict_frame_batch(frame_paths):

    images = []

    valid_paths = []

    for frame_path in frame_paths:

        try:

            with Image.open(frame_path) as image:

                image = image.convert("RGB")

                tensor = image_transform(image)

                images.append(tensor)

                valid_paths.append(frame_path)

        except Exception as error:

            print(
                f"Could not process {frame_path.name}: {error}"
            )

    if not images:
        return []

    batch = torch.stack(images).to(DEVICE)

    with torch.inference_mode():

        logits = model(batch)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    results = []

    for index, frame_path in enumerate(valid_paths):

        fake_probability = probabilities[index, 0].item()

        real_probability = probabilities[index, 1].item()

        predicted_class = int(
            torch.argmax(probabilities[index]).item()
        )

        results.append({

            "frame_filename": frame_path.name,

            "predicted_label": CLASS_NAMES[predicted_class],

            "predicted_class": predicted_class,

            "fake_probability": round(
                fake_probability * 100, 2
            ),

            "real_probability": round(
                real_probability * 100, 2
            ),

            "confidence": round(
                max(fake_probability, real_probability) * 100,
                2
            )

        })

    return results


# ============================================================
# 7. EVALUATE ALL VIDEOS
# ============================================================

video_results = []

frame_results = []

for category in ["fake", "real"]:

    category_dir = FRAME_DIR / category

    if not category_dir.exists():

        print(f"\nMissing category directory: {category_dir}")

        continue

    actual_class = 0 if category == "fake" else 1

    print("\n" + "=" * 60)

    print(f"EVALUATING {category.upper()} VIDEOS")

    print("=" * 60)

    video_folders = sorted(
        folder for folder in category_dir.iterdir()
        if folder.is_dir()
    )

    for video_folder in video_folders:

        print(f"\nProcessing: {video_folder.name}")

        frame_paths = sorted(
            path for path in video_folder.iterdir()
            if path.suffix.lower() in (
                ".jpg",
                ".jpeg",
                ".png"
            )
        )

        if not frame_paths:

            print("No extracted frames found. Skipping.")

            continue

        current_frame_results = []

        # Process frames in batches

        for start in range(0, len(frame_paths), BATCH_SIZE):

            batch_paths = frame_paths[
                start:start + BATCH_SIZE
            ]

            batch_results = predict_frame_batch(
                batch_paths
            )

            current_frame_results.extend(
                batch_results
            )

        if not current_frame_results:

            print("No frames could be evaluated.")

            continue

        # ----------------------------------------------------
        # SAVE FRAME-LEVEL RESULTS
        # ----------------------------------------------------

        for result in current_frame_results:

            frame_record = {
                "video_name": video_folder.name,
                "actual_label": category,
                **result
            }

            frame_results.append(frame_record)

        # ----------------------------------------------------
        # AGGREGATE FRAME PROBABILITIES
        # ----------------------------------------------------

        total_frames = len(current_frame_results)

        average_fake_probability = sum(
            item["fake_probability"]
            for item in current_frame_results
        ) / total_frames

        average_real_probability = sum(
            item["real_probability"]
            for item in current_frame_results
        ) / total_frames

        predicted_class = (
            0
            if average_fake_probability >= average_real_probability
            else 1
        )

        predicted_label = CLASS_NAMES[predicted_class]

        confidence = max(
            average_fake_probability,
            average_real_probability
        )

        correct = predicted_class == actual_class

        video_record = {

            "video_name": video_folder.name,

            "actual_label": category,

            "predicted_label": predicted_label,

            "actual_class": actual_class,

            "predicted_class": predicted_class,

            "average_fake_probability": round(
                average_fake_probability, 2
            ),

            "average_real_probability": round(
                average_real_probability, 2
            ),

            "confidence": round(confidence, 2),

            "frames_evaluated": total_frames,

            "correct": correct

        }

        video_results.append(video_record)

        print("Actual label:", category)

        print("Predicted label:", predicted_label)

        print(
            "Fake probability:",
            f"{average_fake_probability:.2f}%"
        )

        print(
            "Real probability:",
            f"{average_real_probability:.2f}%"
        )

        print("Frames evaluated:", total_frames)

        print("Correct prediction:", correct)


# ============================================================
# 8. SAVE FRAME-LEVEL REPORT
# ============================================================

frame_report_path = (
    OUTPUT_DIR / "frame_level_predictions.csv"
)

frame_fields = [
    "video_name",
    "actual_label",
    "frame_filename",
    "predicted_label",
    "predicted_class",
    "fake_probability",
    "real_probability",
    "confidence"
]

with open(
    frame_report_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=frame_fields
    )

    writer.writeheader()

    writer.writerows(frame_results)


# ============================================================
# 9. SAVE VIDEO-LEVEL REPORT
# ============================================================

video_report_path = (
    OUTPUT_DIR / "video_level_predictions.csv"
)

video_fields = [
    "video_name",
    "actual_label",
    "predicted_label",
    "actual_class",
    "predicted_class",
    "average_fake_probability",
    "average_real_probability",
    "confidence",
    "frames_evaluated",
    "correct"
]

with open(
    video_report_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=video_fields
    )

    writer.writeheader()

    writer.writerows(video_results)


# ============================================================
# 10. CALCULATE VIDEO-LEVEL METRICS
# ============================================================

if not video_results:

    raise RuntimeError(
        "No videos were successfully evaluated."
    )

actual_labels = [
    item["actual_class"]
    for item in video_results
]

predicted_labels = [
    item["predicted_class"]
    for item in video_results
]

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

precision = precision_score(
    actual_labels,
    predicted_labels,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    actual_labels,
    predicted_labels,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    actual_labels,
    predicted_labels,
    pos_label=1,
    zero_division=0
)

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1],
    target_names=["Fake", "Real"],
    zero_division=0
)


# ============================================================
# 11. SAVE CONFUSION MATRIX
# ============================================================

confusion_path = (
    OUTPUT_DIR / "confusion_matrix.csv"
)

with open(
    confusion_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Actual / Predicted",
        "Fake",
        "Real"
    ])

    writer.writerow([
        "Fake",
        matrix[0, 0],
        matrix[0, 1]
    ])

    writer.writerow([
        "Real",
        matrix[1, 0],
        matrix[1, 1]
    ])


# ============================================================
# 12. SAVE METRICS
# ============================================================

metrics = {

    "total_videos_evaluated": len(video_results),

    "total_frames_evaluated": len(frame_results),

    "accuracy": round(accuracy, 4),

    "precision_real_class": round(precision, 4),

    "recall_real_class": round(recall, 4),

    "f1_score_real_class": round(f1, 4),

    "confusion_matrix": matrix.tolist(),

    "classification_report": report

}

metrics_path = OUTPUT_DIR / "evaluation_metrics.json"

with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

correct_count = sum(
    1 for item in video_results
    if item["correct"]
)

incorrect_count = len(video_results) - correct_count

print("\n" + "=" * 60)

print("VIDEO MODEL EVALUATION COMPLETED")

print("=" * 60)

print("Videos evaluated:", len(video_results))

print("Frames evaluated:", len(frame_results))

print("Correct predictions:", correct_count)

print("Incorrect predictions:", incorrect_count)

print("\nVIDEO-LEVEL METRICS")

print("-" * 40)

print(f"Accuracy:  {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall:    {recall:.4f}")

print(f"F1-score:  {f1:.4f}")

print("\nClassification Report:")

print(report)

print("\nConfusion Matrix:")

print(matrix)

print("\nReports saved in:")

print(OUTPUT_DIR)

print("\nEvaluation finished successfully.")
