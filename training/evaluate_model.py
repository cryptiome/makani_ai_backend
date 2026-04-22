import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.services.feature_extractor import extract_feature_vector_as_list
from app.services.matcher import find_best_match


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
LABELS_FILE = BASE_DIR / "data" / "labels" / "places_metadata.json"
OUTPUT_DIR = BASE_DIR / "data" / "embeddings"
OUTPUT_FILE = OUTPUT_DIR / "evaluation_report.json"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_places_metadata():
    if not LABELS_FILE.exists():
        raise FileNotFoundError(f"Metadata file not found: {LABELS_FILE}")

    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_image_files(folder_path: Path):
    if not folder_path.exists() or not folder_path.is_dir():
        return []

    return [
        file_path for file_path in sorted(folder_path.iterdir())
        if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS
    ]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    places = load_places_metadata()

    y_true = []
    y_pred = []
    confidences = []
    detailed_results = []

    print("Starting model evaluation...\n")

    for place in places:
        folder_name = place["folderName"]
        true_place_id = place["placeId"]
        folder_path = RAW_DIR / folder_name

        image_files = get_image_files(folder_path)

        if not image_files:
            print(f"Skipping {folder_name}: no images found")
            continue

        print(f"Evaluating place: {folder_name} ({len(image_files)} images)")

        for image_path in image_files:
            query_vector = extract_feature_vector_as_list(image_path)
            result = find_best_match(query_vector, threshold=0.75)

            y_true.append(true_place_id)

            if result["success"]:
                predicted_place_id = result["matched_place_id"]
                confidence = result["confidence"]
            else:
                best_candidate = result.get("best_candidate")
                predicted_place_id = best_candidate["placeId"] if best_candidate else "unknown"
                confidence = result.get("confidence", 0.0)

            y_pred.append(predicted_place_id)
            confidences.append(confidence)

            detailed_results.append({
                "imageName": image_path.name,
                "folderName": folder_name,
                "truePlaceId": true_place_id,
                "predictedPlaceId": predicted_place_id,
                "success": result["success"],
                "confidence": confidence
            })

    accuracy = accuracy_score(y_true, y_pred)

    label_ids = [place["placeId"] for place in places]
    label_names = [place["nameEn"] for place in places]

    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(y_true, y_pred, labels=label_ids)

    evaluation_summary = {
        "totalSamples": len(y_true),
        "correctPredictions": int(np.sum(np.array(y_true) == np.array(y_pred))),
        "wrongPredictions": int(np.sum(np.array(y_true) != np.array(y_pred))),
        "accuracy": float(accuracy),
        "averageConfidence": float(np.mean(confidences)) if confidences else 0.0,
        "classificationReport": report,
        "confusionMatrix": matrix.tolist(),
        "labelOrder": [
            {
                "placeId": place["placeId"],
                "nameEn": place["nameEn"],
                "folderName": place["folderName"]
            }
            for place in places
        ],
        "detailedResults": detailed_results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, ensure_ascii=False, indent=2)

    print("\nEvaluation completed.")
    print(f"Total samples: {evaluation_summary['totalSamples']}")
    print(f"Accuracy: {evaluation_summary['accuracy']:.4f}")
    print(f"Average confidence: {evaluation_summary['averageConfidence']:.4f}")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()