import cv2
import numpy as np
from skimage.feature import hog

def predict_image(model, image_path):

    # Load image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Resize
    img = cv2.resize(img, (128, 128))

    # Extract HOG features
    features = hog(
        img,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    features = features.reshape(1, -1)

    # Prediction
    prediction = model.predict(features)[0]

    # Confidence probability
    probabilities = model.predict_proba(features)[0]

    confidence = np.max(probabilities) * 100

    # Label
    label = "NORMAL" if prediction == 0 else "PNEUMONIA"

    return label, confidence