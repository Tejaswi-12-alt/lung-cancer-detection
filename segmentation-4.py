import cv2
import numpy as np

def segment_lung(image):

    img = (image*255).astype("uint8")

    _,thresh = cv2.threshold(img,60,255,cv2.THRESH_BINARY)

    kernel = np.ones((5,5),np.uint8)

    mask = cv2.morphologyEx(thresh,cv2.MORPH_CLOSE,kernel)

    segmented = cv2.bitwise_and(img,img,mask=mask)

    segmented = segmented/255.0

    return segmented