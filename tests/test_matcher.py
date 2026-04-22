import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.feature_extractor import extract_feature_vector_as_list
from app.services.matcher import find_best_match


sample_image = "data/raw/safa/safa_01.jpg"

query_vector = extract_feature_vector_as_list(sample_image)
result = find_best_match(query_vector, threshold=0.75)

print(result)