import argparse
import os
import numpy as np
from single_file import main
from pathlib import Path
import concurrent.futures


def process_file(i, name, args, save_dir):
    name = ".".join(name.split(".")[:-1])
    save_path = save_dir + f"{name}.calm"
    if os.path.isfile(save_path):
        return
    main(
        model_path=args.model_path,
        size=args.size,
        step=args.step,
        root=args.root,
        name=name,
        save_path=save_path,
        tqdm_desc=f"{i + 1}/{len([i for i in os.listdir(args.root) if not i.endswith('.json')])}: {name}",
        preview=args.preview,
        crop_thread_num=args.crop_thread_num,  # NEW
        unit8=args.quant_uint8,
    )


def fname2coord(fname):
    xy = fname.replace("_", "-").split(".")[-2]
    _, x, y = xy.split("-")
    return int(x), int(y)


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
    parser.add_argument(
        "--center_name",
        type=str,
        default="lenobl_4-10.jpg",
        help="If set it will start with dataset images closer to given image",
    )
    parser.add_argument("--save_dir", type=str, help="Output save dir")

    # NEW ARGUMENTS ADDED
    parser.add_argument(
        "--img_thread_num", type=int, default=1, help="Number of img worker threads"
    )
    parser.add_argument(
        "--crop_thread_num", type=int, default=10, help="Number of crop worker threads"
    )
    parser.add_argument("--quant_uint8", type=bool, default=True, help="Quant to uint8")

    # parser.add_argument(
    #     "--model_thread_num", type=int, default=1, help="Number of model worker threads"
    # )

    args = parser.parse_args()
    save_dir = args.save_dir or "./res_new_step/"

    file_list = sorted(
        [i for i in os.listdir(args.root) if not i.endswith(".json")], key=fname2coord
    )
    if args.center_name != "":
        center_coord = np.array(fname2coord(args.center_name))
        file_list = sorted(
            file_list,
            key=lambda fname: np.linalg.norm(fname2coord(fname) - center_coord),
        )

    # Thread pool with configurable workers
    max_workers = min(args.img_thread_num, len(file_list))

    if args.center_name != "":
        print("Processing files in parallel with thread pool...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_name = {
            executor.submit(process_file, i, name, args, save_dir): name
            for i, name in enumerate(file_list)
        }

        # Process completed tasks as they finish
        for i, name in enumerate(file_list):
            if args.center_name != "":
                cur_dist = np.linalg.norm(fname2coord(name) - center_coord)
                print(f"Current map img dist ({name}): {round(cur_dist, 3)}")

            # Wait for this specific file's task to complete
            future = [f for f, n in future_to_name.items() if n == name][0]
            future.result()  # Wait and get result (raises exception if failed)
