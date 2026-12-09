import os
import cv2
import numpy as np
from tqdm import tqdm
from skimage.feature import hog

def load_data(folder):
    images = []
    labels = []

    for label in ["NORMAL", "PNEUMONIA"]:
        path = os.path.join(folder, label)
        class_num = 0 if label == "NORMAL" else 1

        for img in tqdm(os.listdir(path)):
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (128, 128))

            features = hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys'
            )

            images.append(features)
            labels.append(class_num)

    return np.array(images), np.array(labels)