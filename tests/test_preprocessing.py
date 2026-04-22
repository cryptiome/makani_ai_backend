import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.image_preprocessing import preprocess_image, preprocess_image_with_batch_dim


sample_image = "data/raw/safa/safa_01.jpg"

tensor = preprocess_image(sample_image)
print("Tensor shape without batch:", tensor.shape)

batched_tensor = preprocess_image_with_batch_dim(sample_image)
print("Tensor shape with batch:", batched_tensor.shape)