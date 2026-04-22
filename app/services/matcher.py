import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parents[2]
REFERENCE_FEATURES_FILE = BASE_DIR / "data" / "embeddings" / "reference_features.json"


def load_reference_features():
    if not REFERENCE_FEATURES_FILE.exists():
        raise FileNotFoundError(f"Reference features file not found: {REFERENCE_FEATURES_FILE}")

    with open(REFERENCE_FEATURES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_similarity(query_vector, reference_vector):
    query_array = np.array(query_vector, dtype=np.float32).reshape(1, -1)
    reference_array = np.array(reference_vector, dtype=np.float32).reshape(1, -1)

    score = cosine_similarity(query_array, reference_array)[0][0]
    return float(score)


def find_best_match(query_vector, threshold=0.75):
    reference_entries = load_reference_features()

    if not reference_entries:
        return {
            "success": False,
            "message": "No reference features available."
        }

    best_match = None
    best_score = -1.0

    for entry in reference_entries:
        reference_vector = entry["featureVector"]
        score = compute_similarity(query_vector, reference_vector)

        if score > best_score:
            best_score = score
            best_match = entry

    if best_match is None:
        return {
            "success": False,
            "message": "No match found."
        }

    if best_score < threshold:
        return {
            "success": False,
            "message": "Location could not be confidently identified.",
            "best_candidate": {
                "placeId": best_match["placeId"],
                "folderName": best_match["folderName"],
                "nameAr": best_match["nameAr"],
                "nameEn": best_match["nameEn"],
                "category": best_match["category"],
                "lat": best_match["lat"],
                "lng": best_match["lng"]
            },
            "confidence": best_score
        }

    return {
        "success": True,
        "matched_place_id": best_match["placeId"],
        "folderName": best_match["folderName"],
        "name_ar": best_match["nameAr"],
        "name_en": best_match["nameEn"],
        "category": best_match["category"],
        "lat": best_match["lat"],
        "lng": best_match["lng"],
        "confidence": best_score
    }