
import os
import cv2
import csv

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(BASE_DIR)
PROJECT_DIR = os.path.dirname(ML_DIR)

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "video_test_dataset"
)

MANIFEST_PATH = os.path.join(
    DATASET_DIR,
    "dataset_manifest.csv"
)

REPORT_PATH = os.path.join(
    DATASET_DIR,
    "video_validation_report.csv"
)

CATEGORIES = ["fake", "real"]

SUPPORTED_FORMATS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
)

MAX_FRAMES_TO_TEST = 5


# ==========================================
# VALIDATE INDIVIDUAL VIDEO
# ==========================================

def validate_video(filepath):

    cap = cv2.VideoCapture(filepath)

    if not cap.isOpened():
        return {
            "status": "Unreadable",
            "duration": 0,
            "fps": 0,
            "width": 0,
            "height": 0,
            "frame_count": 0,
            "frames_extracted": 0,
            "error": "Unable to open video"
        }

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    duration = (
        frame_count / fps
        if fps > 0 else 0
    )

    frames_extracted = 0

    # Test representative frame extraction
    if frame_count > 0:

        sample_count = min(
            frame_count,
            MAX_FRAMES_TO_TEST
        )

        frame_indices = [
            round(
                i * (frame_count - 1) /
                max(sample_count - 1, 1)
            )
            for i in range(sample_count)
        ]

        for frame_index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = cap.read()

            if success and frame is not None:
                frames_extracted += 1

    cap.release()

    if (
        fps <= 0
        or frame_count <= 0
        or width <= 0
        or height <= 0
    ):
        status = "Invalid metadata"

    elif frames_extracted == 0:
        status = "Frame extraction failed"

    elif frames_extracted < min(
        frame_count,
        MAX_FRAMES_TO_TEST
    ):
        status = "Partially readable"

    else:
        status = "Valid"

    return {
        "status": status,
        "duration": round(duration, 2),
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "frames_extracted": frames_extracted,
        "error": ""
    }


# ==========================================
# LOAD ORIGINAL MANIFEST
# ==========================================

manifest_data = {}

if os.path.exists(MANIFEST_PATH):

    with open(
        MANIFEST_PATH,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            filename = row.get("filename", "").strip()

            if filename:
                manifest_data[filename] = row

else:
    print("WARNING: Dataset manifest not found.")


# ==========================================
# VALIDATE DATASET
# ==========================================

results = []

for category in CATEGORIES:

    category_dir = os.path.join(
        DATASET_DIR,
        category
    )

    if not os.path.isdir(category_dir):
        print(f"\nMissing folder: {category_dir}")
        continue

    print(f"\n========== {category.upper()} VIDEOS ==========")

    for filename in sorted(os.listdir(category_dir)):

        if not filename.lower().endswith(SUPPORTED_FORMATS):
            continue

        filepath = os.path.join(
            category_dir,
            filename
        )

        print(f"\nChecking: {filename}")

        video_info = validate_video(filepath)

        metadata = manifest_data.get(filename, {})

        result = {
            "filename": filename,
            "label": category,
            "invid_id": metadata.get("invid_id", ""),
            "original_source_url": metadata.get("source_url", ""),
            "verification_status": metadata.get(
                "verification_status", "Not recorded"
            ),
            "status": video_info["status"],
            "duration_seconds": video_info["duration"],
            "fps": video_info["fps"],
            "width": video_info["width"],
            "height": video_info["height"],
            "frame_count": video_info["frame_count"],
            "frames_extracted": video_info["frames_extracted"],
            "error": video_info["error"]
        }

        results.append(result)

        print(
            f"Status: {video_info['status']}\n"
            f"Resolution: {video_info['width']}x"
            f"{video_info['height']}\n"
            f"FPS: {video_info['fps']}\n"
            f"Duration: {video_info['duration']} seconds\n"
            f"Frames extracted: "
            f"{video_info['frames_extracted']}"
        )


# ==========================================
# SAVE VALIDATION REPORT
# ==========================================

fieldnames = [
    "filename",
    "label",
    "invid_id",
    "original_source_url",
    "verification_status",
    "status",
    "duration_seconds",
    "fps",
    "width",
    "height",
    "frame_count",
    "frames_extracted",
    "error"
]

os.makedirs(DATASET_DIR, exist_ok=True)

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# FINAL SUMMARY
# ==========================================

valid_count = sum(
    1 for item in results
    if item["status"] == "Valid"
)

invalid_count = len(results) - valid_count

fake_count = sum(
    1 for item in results
    if item["label"] == "fake"
)

real_count = sum(
    1 for item in results
    if item["label"] == "real"
)

print("\n======================================")
print("VIDEO DATASET VALIDATION COMPLETED")
print("======================================")

print("Total videos found:", len(results))
print("Fake videos:", fake_count)
print("Real videos:", real_count)
print("Valid videos:", valid_count)
print("Videos requiring attention:", invalid_count)

print("\nValidation report saved at:")
print(REPORT_PATH)
