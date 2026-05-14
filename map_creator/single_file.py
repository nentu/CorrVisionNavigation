import argparse
from queue import Queue
from threading import Thread
import time

# import imports
import numpy as np
from pyproj import Transformer
from pyproj import CRS
import cv2
from tqdm import tqdm
from alm_utils import clear_dir, copy_crop, get_crop_grid, check_res_dir
from crop import Crop, dump_crops, PointDescriptorType, quant_crop
from onnx_inference import Model, input_resolution

from MapImgJson import MapJpgJson
from pathlib import Path

cv2.setNumThreads(-1)


def worker_crop(center_crop_queue, mm, model, size, img_mask_queue):
    while not center_crop_queue.empty():
        ll_center = center_crop_queue.get()
        crop_img, mtx = mm.get_crop_by_center(ll_center, np.array([size, size]), 2)
        crop_img_pre, mask = model.preprocess(crop_img)
        img_mask_queue.put([ll_center, crop_img_pre, mask])


def worker_emb(
    img_mask_queue, model, meter_per_pix, save_crop_queue, name, n, crop_data_type
):
    with tqdm(total=n, desc=name, disable=not name) as pbar:
        while n > save_crop_queue.qsize():
            ll_center, crop_img_pre, mask = img_mask_queue.get()
            # Step 2
            vec = model.apply(crop_img_pre, mask)
            crop = Crop(*ll_center, alt=0, meter_per_pix=meter_per_pix, emb=vec)
            save_crop_queue.put(quant_crop(crop, crop_data_type))
            if name:
                pbar.update(1)
                pbar.refresh()


def main(
    model_path,
    size,
    step,
    root,
    name,
    save_path,
    tqdm_desc="",
    preview=False,
    crop_thread_num=10,
    unit8=False,
):
    check_res_dir(save_path)

    model = Model(model_path)

    mm = MapJpgJson(root)
    for img in mm.img_list:
        if str(img.data_path.split(".")[-2]).endswith(name):
            break
    else:
        print(f"ERROR: Can't find name; {name}")
        exit(-1)

    transformer = Transformer.from_crs(mm.default_crs, CRS.from_epsg(4326))

    # Center lists
    center_crop_queue = Queue()
    center_list = get_crop_grid(img, step, np.array([size]))
    np.random.shuffle(center_list)
    center_crop_queue.queue.extend(center_list)

    img_mask_queue = Queue()
    # Use configurable thread numbers
    for _ in range(crop_thread_num):
        t = Thread(
            target=worker_crop,
            args=(center_crop_queue, mm, model, size, img_mask_queue),
            daemon=True,
        )
        t.start()

    save_crop_queue = Queue()
    dtype = [
        PointDescriptorType.e_ptdsc_type_sp0float,
        PointDescriptorType.e_ptdsc_type_sp1uchar,
    ][unit8]
    worker_emb(
        img_mask_queue,
        model,
        int(size / input_resolution),
        save_crop_queue,
        name=tqdm_desc,
        n=len(center_list),
        crop_data_type=dtype,
    )
    # if preview:
    #     with tqdm(total=len(center_list), desc="Crop task") as pbar:
    #         prev_time = time.perf_counter()
    #         while not center_crop_queue.empty():
    #             # if time.perf_counter() - prev_time < 0.5:
    #             #     continue
    #             time.sleep(0.5)
    #             prev_time = time.perf_counter()
    #             cur_n = len(center_list) - center_crop_queue.qsize()
    #             pbar.n = cur_n
    #             pbar.refresh()
    # if preview:
    #     cv2.destroyAllWindows()

    # Save to file
    dump_crops(
        *transformer.transform(*img.left_bottom),
        *transformer.transform(*img.right_top),
        list(save_crop_queue.queue),
        save_path,
        dtype,
    )


if __name__ == "__main__":
    home_dir = Path.home()
    parser = argparse.ArgumentParser(description="Process satellite imagery crops.")
    parser.add_argument(
        "--model_path",
        default="{}/data/workdir-2.0/sim_model_raw_mask_2_inputs.onnx".format(home_dir),
        type=str,
        help="Path to ONNX model",
    )
    parser.add_argument("--size", type=int, default=3000, help="Crop size in meters")
    parser.add_argument(
        "--preview", type=bool, default=False, help="Need images preview"
    )
    parser.add_argument(
        "--step", type=int, default=500, help="Step size for cropping in meters"
    )
    parser.add_argument(
        "--root",
        type=str,
        default="{}/data/SatData/LenObl..GrayScale/".format(home_dir),
        help="Root data directory",
    )
    parser.add_argument("--name", type=str, default="lenobl_4-9", help="Img name")
    parser.add_argument("--save_path", type=str, help="Output save path")
    # NEW ARGUMENTS ADDED
    parser.add_argument(
        "--crop_thread_num", type=int, default=10, help="Number of crop worker threads"
    )

    parser.add_argument("--quant_uint8", type=int, default=True, help="Quant to uint8")
    # parser.add_argument(
    #     "--model_thread_num", type=int, default=1, help="Number of model worker threads"
    # )

    args = parser.parse_args()
    save_path = args.save_path or f"./res_new_step/{args.name}.calm"
    main(
        model_path=args.model_path,
        size=args.size,
        step=args.step,
        root=args.root,
        name=args.name,
        save_path=save_path,
        preview=args.preview,
        tqdm_desc=args.name,
        crop_thread_num=args.crop_thread_num,  # PASS NEW ARGS
        unit8=args.quant_uint8,
    )
