import skimage
from skimage import io
from skimage.color import rgb2gray
from skimage import io, filters, color, restoration
import matplotlib.pyplot as plt

def load_as_gray(path):
    original = io.imread(path)
    if original.ndim == 3 and original.shape[-1] == 4:  # RGBA
        original = original[:, :, :3]
    elif original.ndim == 2:  # Already grayscale
        return original
    return rgb2gray(original)

path = "1408B_outcrop.jpg"

# Display original
original = io.imread(path)
#plt.imshow(original)
#plt.title("Original")
#plt.axis('off')
#plt.show()

# Convert and display grayscale
grayscale = load_as_gray(path)
plt.imshow(grayscale, cmap='gray')
plt.title("Grayscale")
plt.axis('off')
plt.show()


threshold_value = skimage.filters.threshold_otsu(grayscale)
binary = grayscale > threshold_value
plt.imshow(binary, cmap = "gray")
plt.title("Binary")
plt.axis('off')
plt.show()

denoised = restoration.denoise_bilateral(grayscale, sigma_color=0.05, sigma_spatial=15)
threshold_value_denoised = skimage.filters.threshold_otsu(denoised)
binary_denoised = denoised > threshold_value_denoised
plt.imshow(binary_denoised, cmap = "gray")
plt.title("Binary_denoised")
plt.axis('off')
plt.show()

from skimage.filters import gaussian
smoothed = gaussian(grayscale, sigma=1)
threshold_value_smoothed = skimage.filters.threshold_otsu(smoothed)
binary_smoothed = smoothed > threshold_value_smoothed
plt.imshow(binary_smoothed, cmap = "gray")
plt.title("Binary smoothed")
plt.axis('off')
plt.show()

# --- Calculate the final "combined" binary mask ---
combined_smooth = gaussian(smoothed, sigma=1)
threshold_value_combined = skimage.filters.threshold_otsu(combined_smooth)
binary_combined = combined_smooth > threshold_value_combined

# --- Prepare list of images and titles ---
images = [original, grayscale, binary, binary_denoised, binary_smoothed, binary_combined]
titles = ["Original", "Grayscale", "Binary Otsu", "Binary Denoised", "Binary Smoothed", "Binary Combined"]

# --- Plot ---
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for ax, img, title in zip(axes, images, titles):
    if img.ndim == 2:
        ax.imshow(img, cmap='gray')
    else:
        ax.imshow(img)
    ax.set_title(title)
    ax.axis('off')

plt.tight_layout()
plt.show()