import httpx
import tqdm
import pickle
import os
import rasterio
import cv2
import numpy as np
from os import path as opath
from rasterio.windows import Window

import logging

logger = logging.getLogger("concurency_loader")

logging.basicConfig(
    filename="/home/artem/Documents/relocation/source/data_mining/utils/concurency_loader.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


STORAGE_PATH = "/media/artem/Seagate Expansion Drive/area_dataset_cache"


def read_with_progress(filename, block_height=128, band_list=[1, 2, 3]):
    with rasterio.open(filename) as src:
        width = src.width
        height = src.height
        count = len(band_list)  # number of bands

        # Calculate number of blocks vertically
        num_blocks = (height + block_height - 1) // block_height

        # Prepare an empty array to hold the full image
        # Shape: (bands, height, width)
        img = np.empty((count, height, width), dtype=src.dtypes[0])

        # Initialize progress bar
        pbar = tqdm.tqdm(total=num_blocks, desc=filename.split('/')[-1])
        for i in range(num_blocks):
            row_off = i * block_height
            win_height = min(block_height, height - row_off)
            window = Window(col_off=0, row_off=row_off, width=width, height=win_height)

            # Read the window for all bands
            data = src.read(band_list, window=window)

            # Place data into the correct slice of the output array
            img[:, row_off : row_off + win_height, :] = data

            pbar.update(1)

        pbar.close()
        return img, src.profile


def download_gray_img(url: str, output_name: str):
    logger.info("Start loading: " + url)
    img, profile = read_with_progress(url, band_list=[1, 2, 3])
    logger.info("Loaded")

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

    # Update profile for single band, uint8
    profile.update(dtype=rasterio.uint8, count=1)

    with rasterio.open(output_name, "w", **profile) as dst:
        dst.write(gray, 1)
    logger.info("Compressed")


# Main function to initiate downloads
def main(path):
    """
    Downloads multiple files concurrently using asyncio.
    """

    with open(opath.join(path, "savelist"), "rb") as fp:  # Unpickling
        urls = pickle.load(fp)

    for i, (url, dataset_fname) in enumerate(urls):
        load_name = url.split("/", 3)[-1].replace("/", "_")
        storage_fname = opath.join(STORAGE_PATH, load_name)

        if not opath.isfile(storage_fname):
            logger.info("Can not find file: " + storage_fname)
            download_gray_img(url, storage_fname)

        if opath.isfile(opath.join(path, dataset_fname)):
            continue

        os.symlink(
            opath.join(STORAGE_PATH, storage_fname),
            opath.join(path, dataset_fname),
        )
        logger.info(f"Create link: {opath.join(path, dataset_fname)} > {storage_fname}")


if __name__ == "__main__":
    root = "/home/artem/Documents/relocation/dataset/Michigan_map/"
    urls_list = list()

    for area_id, area in enumerate(os.listdir(root)):
        logger.info(f"Started: {area}")
        for time in os.listdir(opath.join(root, area)):
            path = opath.join(root, area, time)
            if not opath.isdir(path):
                continue
            if "savelist" not in os.listdir(path):
                continue
            logger.info(f"Started: {time}")
            main(path)
