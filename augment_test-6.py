import os
import cv2
import numpy as np

# input folders
benign_input = "test_images/benign"
malignant_input = "test_images/malignant"

# output folders
benign_output = "aug_test/benign"
malignant_output = "aug_test/malignant"

os.makedirs(benign_output, exist_ok=True)
os.makedirs(malignant_output, exist_ok=True)

# how many total images you want per class
TARGET_COUNT = 1000   # 1000 benign + 1000 malignant = 2000 total

def augment_image(img):
    augmented_images = []

    # rotation
    for angle in [-15, -10, 10, 15]:
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
        rotated = cv2.warpAffine(img, M, (w, h))
        augmented_images.append(rotated)

    # flip
    augmented_images.append(cv2.flip(img, 1))  # horizontal

    # noise
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    noisy = cv2.add(img, noise)
    augmented_images.append(noisy)

    # zoom
    h, w = img.shape
    crop = img[int(0.1*h):int(0.9*h), int(0.1*w):int(0.9*w)]
    zoom = cv2.resize(crop, (w, h))
    augmented_images.append(zoom)

    return augmented_images


def process_class(input_folder, output_folder):
    count = 0
    images = os.listdir(input_folder)

    while count < TARGET_COUNT:
        for file in images:
            if count >= TARGET_COUNT:
                break

            path = os.path.join(input_folder, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            # save original also
            cv2.imwrite(f"{output_folder}/img_{count}.jpg", img)
            count += 1

            # generate augmented images
            augmented = augment_image(img)

            for aug in augmented:
                if count >= TARGET_COUNT:
                    break
                cv2.imwrite(f"{output_folder}/img_{count}.jpg", aug)
                count += 1


# run for both classes
process_class(benign_input, benign_output)
process_class(malignant_input, malignant_output)

print("✅ 2000 augmented test images generated!")