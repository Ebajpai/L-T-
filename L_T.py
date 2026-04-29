# ============================================
# 🌲 Forest Cover Monitoring using Drone Images
# ============================================


from google.colab import files
uploaded = files.upload()


import cv2
import numpy as np
import matplotlib.pyplot as plt


image_path = list(uploaded.keys())[0]  
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not loaded. Please check file.")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


lower_green = np.array([30, 40, 40])
upper_green = np.array([90, 255, 255])


mask = cv2.inRange(hsv, lower_green, upper_green)


kernel = np.ones((5,5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)


contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


output = image_rgb.copy()
cv2.drawContours(output, contours, -1, (0,255,0), 2)


green_pixels = np.sum(mask == 255)
total_pixels = image.shape[0] * image.shape[1]

vegetation_percentage = (green_pixels / total_pixels) * 100

print(f"🌿 Vegetation Coverage: {vegetation_percentage:.2f}%")

# Step 11: Display Results
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(mask, cmap='gray')
plt.title("Vegetation Mask")
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(output)
plt.title("Detected Vegetation")
plt.axis('off')

plt.show()
