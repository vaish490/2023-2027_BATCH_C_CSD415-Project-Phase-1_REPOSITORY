
import csv
import os
import yt_dlp

# ==========================================
# CONFIGURATION
# ==========================================



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(BASE_DIR)
PROJECT_DIR = os.path.dirname(ML_DIR)

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "InVID Fake Video Corpus",
    "Fake Video Corpus v2.0"
)

FAKE_TSV = os.path.join(
    DATASET_DIR,
    "fake-video-corpus - fake-videos.tsv"
)

REAL_TSV = os.path.join(
    DATASET_DIR,
    "fake-video-corpus - real-videos.tsv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "video_test_dataset"
)

FAKE_DIR = os.path.join(OUTPUT_DIR, "fake")
REAL_DIR = os.path.join(OUTPUT_DIR, "real")

VIDEOS_PER_CATEGORY = 5
MAX_SIZE = 100 * 1024 * 1024

os.makedirs(FAKE_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)



# ==========================================
# READ TSV FILES
# ==========================================


def read_entries(filepath, label):

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}"
        )

    entries = []

    with open(
        filepath,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file, delimiter="\t")

        print(f"\nColumns in {os.path.basename(filepath)}:")
        print(reader.fieldnames)

        for row in reader:

            url = (row.get("Link") or "").strip()

            if not url:
                continue

            entries.append({
                "id": (row.get("InVID_id") or "").strip(),
                "title": (row.get("Title") or "").strip(),
                "url": url,
                "label": label,
                "comments": (row.get("Comments") or "").strip(),
                "verification": (row.get("Discussed") or "").strip()
            })

    return entries

# ==========================================
# DOWNLOAD VIDEOS
# ==========================================

manifest = []


def download_category(entries, folder, label):

    successful = 0

    for entry in entries:

        if successful >= VIDEOS_PER_CATEGORY:
            break

        video_id = entry["id"] or f"{label}_{successful + 1}"

        print(f"\nDownloading {label}: {video_id}")
        print("Title:", entry["title"])

        output_template = os.path.join(
            folder,
            f"{video_id}.%(ext)s"
        )

        options = {
            "format": "best[height<=480][ext=mp4]/best[height<=480]/best",
            "outtmpl": output_template,
            "merge_output_format": "mp4",
            "noplaylist": True,
            "quiet": False,
            "retries": 2,
            "socket_timeout": 20,
            "max_filesize": MAX_SIZE,
            "cookiesfrombrowser":("chrome",),
        }

        try:

            with yt_dlp.YoutubeDL(options) as ydl:

                info = ydl.extract_info(
                    entry["url"],
                    download=True
                )

                if not info:
                    continue

            downloaded_file = None

            for filename in os.listdir(folder):

                if filename.startswith(video_id + ".") and filename.lower().endswith(
                    (".mp4", ".mkv", ".webm")
                ):
                    downloaded_file = filename
                    break

            if not downloaded_file:
                print("Video file not found after download.")
                continue

            successful += 1

            manifest.append({
                "filename": downloaded_file,
                "dataset_id": video_id,
                "label": label,
                "title": entry["title"],
                "source_url": entry["url"],
                "verification_url": entry["verification"],
                "comments": entry["comments"]
            })

            print("SUCCESS:", downloaded_file)

        except Exception as error:

            print("DOWNLOAD FAILED:", video_id)
            print("Reason:", error)

    print(f"\n{label.upper()} downloaded: {successful}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("Reading InVID Fake Video Corpus...")

    fake_entries = read_entries(FAKE_TSV, "fake")

    real_entries = read_entries(REAL_TSV, "real")

    print("\nFake entries:", len(fake_entries))
    print("Real entries:", len(real_entries))

    download_category(
        fake_entries,
        FAKE_DIR,
        "fake"
    )

    download_category(
        real_entries,
        REAL_DIR,
        "real"
    )

    
    manifest_path = os.path.join(
        OUTPUT_DIR,
        "dataset_manifest.csv"
    )

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "dataset_id",
                "label",
                "title",
                "source_url",
                "verification_url",
                "comments"
            ]
        )

        writer.writeheader()
        writer.writerows(manifest)

    print("\n================================")
    print("DOWNLOAD COMPLETED")
    print("================================")
    print("Total videos:", len(manifest))
    print("Output:", OUTPUT_DIR)
    print("Manifest:", manifest_path)
