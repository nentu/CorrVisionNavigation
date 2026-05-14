import asyncio
import httpx
import tqdm
import pickle
import os
import rasterio
import cv2
import numpy as np
from fake_useragent import UserAgent
from os import path as opath

import logging

logger = logging.getLogger("concurency_loader")

logging.basicConfig(
    filename="/home/artem/Documents/relocation/source/data_mining/utils/concurency_loader.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


STORAGE_PATH = "/media/artem/Seagate Expansion Drive/area_dataset_cache"
BATCH_SIZE = 5


def compress_file(filename: str, output_name: str):
    logger.info("Start compressing: " + filename.split("/")[-1])
    with rasterio.open(filename) as src:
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

        # Update profile for single band, uint8
        profile.update(dtype=rasterio.uint8, count=1)

        with rasterio.open(output_name, "w", **profile) as dst:
            dst.write(gray, 1)
    logger.info("Done compressing: " + filename.split("/")[-1])


def add_file_prefix(path, prefix):
    dir = os.path.sep.join(path.split(os.path.sep)[:-1])
    filename = path.split(os.path.sep)[-1]
    return os.path.join(dir, prefix + filename)


def remove_file_prefix(path, prefix):
    dir = os.path.sep.join(path.split(os.path.sep)[:-1])
    filename = path.split(os.path.sep)[-1]
    return os.path.join(dir, filename[len(prefix) :])


# Function to download files asynchronously
async def download_compress_file(url: str, file_path: str, replace=False):
    """
    Downloads a file from the given URL and saves it with the specified filename.

    :param url: The URL of the file to download.
    :param filename: The name of the file to save.
    """
    filename = file_path.split(os.path.sep)[-1]

    dir = os.path.sep.join(file_path.split(os.path.sep)[:-1])
    filename = file_path.split(os.path.sep)[-1]
    load_path = os.path.join(dir, "part_" + filename)

    if opath.isfile(file_path):  # Already done
        return

    logger.info(f"{filename} start downloading")

    ua = UserAgent()
    headers = {"User-Agent": ua.random}

    with open(load_path, "wb") as f:
        async with httpx.AsyncClient(headers=headers, timeout=20) as client:
            async with client.stream("GET", url) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))

                # Initialize a progress bar using tqdm
                prog_bar = tqdm.tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=filename.split("/")[-1].split("_", 6)[-1][-30:],
                )
                async for chunk in r.aiter_bytes():
                    f.write(chunk)
                    # Update the progress bar
                    prog_bar.update(len(chunk))

    os.rename(load_path, file_path)
    logger.info(f"{filename}: loaded!")


# Main function to initiate downloads
async def main(path):
    """
    Downloads multiple files concurrently using asyncio.
    """
    loop = asyncio.get_running_loop()

    with open(opath.join(path, "savelist"), "rb") as fp:  # Unpickling
        urls = pickle.load(fp)

    need_urls = list()
    for i, (url, _) in enumerate(urls):
        filename = opath.join(
            STORAGE_PATH, url.split("/", 3)[-1].replace("/", "_").split("?")[0]
        )
        compress_name = add_file_prefix(filename, "compress_")
        if not opath.isfile(filename):
            need_urls.append((url, compress_name))
    # return need_urls
    for i in range(0, len(need_urls), BATCH_SIZE):
        # Create tasks for each download and gather them using asyncio.gather
        cur_url_list = need_urls[i : i + BATCH_SIZE]
        tasks = [
            loop.create_task(download_compress_file(url, filename))
            for url, filename in cur_url_list
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

        for _, filename in cur_url_list:
            if not os.path.isfile(filename):
                logger.info(f"No file {filename}")
                if os.path.isfile(add_file_prefix(filename, "part_")):
                    os.remove(add_file_prefix(filename, "part_"))
                    logger.info(f"Remove {add_file_prefix(filename, 'part_')}")

                continue
            compress_file(filename, remove_file_prefix(filename, "compress_"))
            os.remove(filename)

    for i, (url, filename) in enumerate(urls):
        if opath.isfile(opath.join(path, filename)):
            continue
        if not opath.isfile(
            opath.join(STORAGE_PATH, url.split("/", 3)[-1].replace("/", "_").split("?")[0])
        ):
            continue
        os.symlink(
            opath.join(STORAGE_PATH, url.split("/", 3)[-1].replace("/", "_").split("?")[0]),
            opath.join(path, filename.split("?")[0]),
        )


if __name__ == "__main__":
    root = "/home/artem/Documents/relocation/dataset/Michigan_map/"
    urls_list = list()
    while True:
        for area_id, area in enumerate(os.listdir(root)):
            if area_id == 24:
                break
            logger.info(f"Started: {area}")
            for time in os.listdir(opath.join(root, area)):
                path = opath.join(root, area, time)
                if not opath.isdir(path):
                    continue
                if "savelist" not in os.listdir(path):
                    continue
                logger.info(f"Started: {time}")
                asyncio.run(main(path))
        break

    # urls_list = sorted(set(urls_list))

    # for i in range(0, len(urls_list), batch_size):
    #     print(f"Current batch: {i}:{i + batch_size}")
    #     f = open(f"/home/artem/Documents/relocation/source/utils/savelists/savelist_{i}.txt", "w")
    #     f.write("\n".join(urls_list[i : i + batch_size]))
    #     f.close()
