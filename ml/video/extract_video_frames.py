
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

OUTPUT_DIR = os.path.join(
    DATASET_DIR,
    "extracted_frames"
)

CATEGORIES = ["fake", "real"]

MAX_FRAMES = 12

SUPPORTED_FORMATS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# EXTRACT FRAMES FROM VIDEO
# ==========================================

def extract_frames(video_path, output_folder):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Cannot open video.")
        return 0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        print("ERROR: Invalid frame count.")
        return 0

    frame_count = min(total_frames, MAX_FRAMES)

    if frame_count == 1:
        frame_indices = [0]
    else:
        frame_indices = [
            round(
                i * (total_frames - 1) /
                (frame_count - 1)
            )
            for i in range(frame_count)
        ]

    os.makedirs(output_folder, exist_ok=True)

    extracted = 0

    for index, frame_number in enumerate(frame_indices):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, frame = cap.read()

        if not success or frame is None:
            print(f"Could not read frame {frame_number}")
            continue

        output_path = os.path.join(
            output_folder,
            f"frame_{index + 1:02d}.jpg"
        )

        success = cv2.imwrite(output_path, frame)

        if success:
            extracted += 1

    cap.release()

    return extracted


# ==========================================
# PROCESS DATASET
# ==========================================

results = []

for category in CATEGORIES:

    category_dir = os.path.join(
        DATASET_DIR,
        category
    )

    if not os.path.isdir(category_dir):
        print(f"Missing folder: {category_dir}")
        continue

    print(f"\n========== {category.upper()} VIDEOS ==========")

    for filename in sorted(os.listdir(category_dir)):

        if not filename.lower().endswith(SUPPORTED_FORMATS):
            continue

        video_path = os.path.join(
            category_dir,
            filename
        )

        video_name = os.path.splitext(filename)[0]

        frame_output_folder = os.path.join(
            OUTPUT_DIR,
            category,
            video_name
        )

        print(f"\nProcessing: {filename}")

        extracted = extract_frames(
            video_path,
            frame_output_folder
        )

        results.append({
            "filename": filename,
            "label": category,
            "frames_extracted": extracted,
            "status": "Success" if extracted > 0 else "Failed"
        })

        print(f"Frames extracted: {extracted}")


# ==========================================
# SAVE EXTRACTION REPORT
# ==========================================

report_path = os.path.join(
    OUTPUT_DIR,
    "frame_extraction_report.csv"
)

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "label",
            "frames_extracted",
            "status"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# SUMMARY
# ==========================================

total_frames = sum(
    item["frames_extracted"]
    for item in results
)

successful_videos = sum(
    1 for item in results
    if item["status"] == "Success"
)

print("\n======================================")
print("FRAME EXTRACTION COMPLETED")
print("======================================")

print("Videos processed:", len(results))
print("Successful videos:", successful_videos)
print("Total frames extracted:", total_frames)
print("Maximum frames per video:", MAX_FRAMES)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nExtraction report:")
print(report_path)


