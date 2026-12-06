import os
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

base_dir = "Dailyobjects/Iamaphotographer"
os.makedirs(base_dir, exist_ok=True)
figure_dir = Path("figures")
figure_dir.mkdir(exist_ok=True)
filenames = ["tiger.png", "zebra.png", "elephant.png", "giraffe.png"]
filter_names = ["Gaussian blur", "Median blur",
                "Bilateral filter", "Sharpened"]
filtered_images = []

for filename in filenames:
    image_path = os.path.join(base_dir, filename)
    img = cv2.imread(image_path)
    if img is None:
        print("Error: could not load", filename)
        raise FileNotFoundError(image_path)
    print(filename, "shape:", img.shape)

    resized = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    normalized = cv2.normalize(gray, None, 0, 255,
                               cv2.NORM_MINMAX)
    print(f"  Resized: {resized.shape}; grayscale: {gray.shape}")
    print(f"  Gray range: {gray.min()} to {gray.max()}; "
          f"normalized: {normalized.min()} to {normalized.max()}")

    gaussian = cv2.GaussianBlur(gray, (5, 5), 0)
    median = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, 9, 25, 25)
    kernel = np.array([[-1, -1, -1],
                       [-1, 9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    filtered_images.append([gaussian, median, bilateral,
                            sharpened])

    # OpenCV uses BGR; Matplotlib expects RGB for color images.
    displays = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
                gray, normalized]
    titles = ["Original", "Resized 128 x 128", "Grayscale",
              "Normalized grayscale"]
    plt.figure(figsize=(10, 3))
    for column in range(4):
        plt.subplot(1, 4, column + 1)
        plt.imshow(displays[column], cmap="gray", vmin=0, vmax=255)
        plt.title(titles[column], fontsize=10)
        plt.axis("off")
    plt.suptitle(filename)
    plt.tight_layout()
    plt.savefig(figure_dir / f"{Path(filename).stem}_stages.png",
                dpi=200)
    plt.show()

plt.figure(figsize=(9, 9))
for row in range(4):
    for column in range(4):
        plt.subplot(4, 4, row * 4 + column + 1)
        plt.imshow(filtered_images[row][column], cmap="gray",
                   vmin=0, vmax=255)
        if row == 0:
            plt.title(filter_names[column], fontsize=10)
        if column == 0:
            plt.ylabel(Path(filenames[row]).stem.capitalize())
        plt.xticks([])
        plt.yticks([])
plt.tight_layout()
plt.savefig(figure_dir / "image_filters.png", dpi=200)
plt.show()
