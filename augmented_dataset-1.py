import cv2
import os
import random

def augment_images(input_folder, output_folder, target_count=1000):

    os.makedirs(output_folder, exist_ok=True)

    images = os.listdir(input_folder)
    current_count = len(images)

    while current_count < target_count:

        img_name = random.choice(images)

        path = os.path.join(input_folder, img_name)

        img = cv2.imread(path)

        if img is None:
            continue

        aug = img.copy()

        choice = random.randint(1,5)

        if choice == 1:
            aug = cv2.flip(aug,1)

        elif choice == 2:
            aug = cv2.rotate(aug, cv2.ROTATE_90_CLOCKWISE)

        elif choice == 3:
            aug = cv2.rotate(aug, cv2.ROTATE_180)

        elif choice == 4:
            aug = cv2.convertScaleAbs(aug, alpha=1.2, beta=20)

        elif choice == 5:
            noise = cv2.randn(aug.copy(),0,20)
            aug = cv2.add(aug, noise)

        new_name = f"aug_{current_count}.png"

        cv2.imwrite(os.path.join(output_folder,new_name), aug)

        current_count += 1

    print("Augmentation complete:", current_count)

# benign
augment_images("dataset/benign", "dataset/benign", 1000)

# malignant
augment_images("dataset/malignant", "dataset/malignant", 1000)