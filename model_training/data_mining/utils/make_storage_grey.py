import os
import numpy as np
import rasterio
import cv2
from tqdm import tqdm


def process_tiff(input_path, output_path):
    with rasterio.open(input_path) as src:
        # Read all bands and stack to (height, width, bands)
        if src.count == 1:
            return
        img = src.read()
        profile = src.profile

        # If image has multiple bands, transpose to (height, width, bands)
        if img.shape[0] > 1:
            img = np.transpose(img, (1, 2, 0))
            # Convert to uint8 if needed for OpenCV
            if img.dtype != np.uint8:
                # Scale if necessary (e.g., from 16-bit to 8-bit)
                img = ((img / img.max()) * 255).astype(np.uint8)
            # Convert to grayscale with OpenCV
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            # Single band, just squeeze to 2D
            gray = img[0]
            if gray.dtype != np.uint8:
                gray = ((gray / gray.max()) * 255).astype(np.uint8)

        # # Bin into 3 levels: 0, 1, 2
        # thresholds = [85, 170]  # 0-84:0, 85-169:1, 170-255:2
        # binned = np.digitize(gray, bins=thresholds)

        # # Optionally, map 0,1,2 to 0,127,255 for visualization
        # mapped = np.zeros_like(binned, dtype=np.uint8)
        # mapped[binned == 0] = 0
        # mapped[binned == 1] = 127
        # mapped[binned == 2] = 255

        # Update profile for single band, uint8
        profile.update(dtype=rasterio.uint8, count=1)

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(gray, 1)


def main(directory):
    failed_cnt = 0
    for fname in tqdm(os.listdir(directory)):
        if fname.lower().endswith((".tif", ".tiff")):
            input_path = os.path.join(directory, fname)
            output_path = os.path.join(directory, fname)
            try:
                process_tiff(input_path, output_path)
                # print(f"Processed {fname} -> {output_path}")
            except:
                print(f"Failed: {fname}")
                failed_cnt += 1
    print(failed_cnt)


# Example usage
main("/media/artem/Seagate Expansion Drive/area_dataset_cache/")
