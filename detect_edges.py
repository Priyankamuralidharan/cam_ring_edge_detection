import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ── Load Image ──────────────────────────────────────────────
image_path = "input_image.jpg"
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(f"Image not found at: {image_path}")

# ── Preprocessing ────────────────────────────────────────────
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Blur to reduce noise
blurred = cv2.GaussianBlur(gray, (11, 11), 3)

# ── Edge Detection (Canny) ───────────────────────────────────
edges = cv2.Canny(blurred, threshold1=40, threshold2=120)

# ── Find Contours ────────────────────────────────────────────
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
result = img.copy()
cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

# ── Circle Detection (Hough Transform) ──────────────────────
circles = cv2.HoughCircles(
    blurred,
    cv2.HOUGH_GRADIENT,
    dp=1.5,
    minDist=150,
    param1=200,
    param2=80,
    minRadius=100,
    maxRadius=220
)

if circles is not None:
    circles = np.uint16(np.around(circles))
    for c in circles[0, :]:
        cx, cy, r = c[0], c[1], c[2]
        cv2.circle(result, (cx, cy), r, (255, 0, 0), 3)
        cv2.circle(result, (cx, cy), 3, (0, 0, 255), 5)
        print(f"✅ Detected Ring → Center: ({cx}, {cy}), Radius: {r}px")
else:
    print("⚠️ No circles detected.")

# ── Save Output ──────────────────────────────────────────────
os.makedirs("output", exist_ok=True)
cv2.imwrite("output/result.jpg", result)

# ── Show 4 Panels ────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 5))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("1. Original Image")

axes[1].imshow(gray, cmap='gray')
axes[1].set_title("2. Grayscale")

axes[2].imshow(edges, cmap='gray')
axes[2].set_title("3. Canny Edges")

axes[3].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
axes[3].set_title("4. Detected Ring")

for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.savefig("output/comparison.jpg")
plt.show()

print("✅ Done! Output saved to output/")