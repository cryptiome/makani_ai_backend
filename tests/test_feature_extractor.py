import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.feature_extractor import extract_feature_vector, extract_feature_vector_as_list


sample_image = "data/raw/safa/safa_01.jpg"

features = extract_feature_vector(sample_image)
print("Feature tensor shape:", features.shape)

feature_list = extract_feature_vector_as_list(sample_image)
print("Feature vector length:", len(feature_list))
print("First 10 values:", feature_list[:10])