
import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Locate the Codabench model folder
base_dir = Path(__file__).resolve().parent

model_dir = (
    base_dir.parent
    / "codabench-offline-evaluation-main"
    / "codabench-offline-evaluation-main"
    / "shared-task-03"
    / "model"
)

sys.path.insert(0, str(model_dir))

from model import Model

# Load the trained model
model = Model()

# Load 10 real test images
input_dir = model_dir.parent / "input"

images = []

for image_path in sorted(input_dir.glob("*.jpg")):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((32, 32))
    images.append(np.array(image, dtype=np.float32))

# Convert to the required input format
x_test = np.array(images)

print("Input shape:", x_test.shape)

# Predict
predictions = model.predict(x_test)

print("Number of predictions:", len(predictions))
print("Predictions:", predictions)
print("Output shape:", predictions.shape)