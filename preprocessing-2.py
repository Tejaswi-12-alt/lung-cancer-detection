import cv2
import numpy as np

def preprocess_image(image_path):

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img,(256,256))

    img = cv2.GaussianBlur(img,(5,5),0)

    img = img / 255.0

    return img