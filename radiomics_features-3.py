import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy, label, regionprops
from scipy.stats import skew, kurtosis
import cv2


def extract_features(image):

    image = (image * 255).astype("uint8")

    features = []

    # --------------------
    # First-order features
    # --------------------

    features.append(np.mean(image))
    features.append(np.std(image))
    features.append(np.var(image))
    features.append(np.median(image))
    features.append(np.max(image))
    features.append(np.min(image))

    features.append(skew(image.flatten()))
    features.append(kurtosis(image.flatten()))

    features.append(shannon_entropy(image))

    # --------------------
    # GLCM Texture Features
    # --------------------

    glcm = graycomatrix(image, [1], [0], 256, symmetric=True, normed=True)

    features.append(graycoprops(glcm, 'contrast')[0, 0])
    features.append(graycoprops(glcm, 'dissimilarity')[0, 0])
    features.append(graycoprops(glcm, 'homogeneity')[0, 0])
    features.append(graycoprops(glcm, 'energy')[0, 0])
    features.append(graycoprops(glcm, 'correlation')[0, 0])
    features.append(graycoprops(glcm, 'ASM')[0, 0])

    # --------------------
    # Shape features
    # --------------------

    _, thresh = cv2.threshold(image, 50, 255, cv2.THRESH_BINARY)

    labeled = label(thresh)

    regions = regionprops(labeled)

    if regions:

        region = max(regions, key=lambda r: r.area)

        features.append(region.area)
        features.append(region.perimeter)
        features.append(region.eccentricity)
        features.append(region.extent)
        features.append(region.solidity)

    else:

        features.extend([0,0,0,0,0])

    return features