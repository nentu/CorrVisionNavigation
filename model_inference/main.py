import os
import time

from matplotlib import pyplot as plt
from visual_search import VisualSearch, create_mask

# Example usage
if __name__ == "__main__":
    import cv2
    from plotly import express as px

    alm = VisualSearch(
        "./data/sim_model_raw_mask_2_inputs.",
        "./map/",
        legacy_model=True,
    )

    default_img_id = "1234"
    root = "/home/artem/Documents/relocation/data/begunizi/summer_14_2_view/tv"
    cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
    while True:
        img_id = input("Input image id: ")
        if img_id == "q":
            break
        if img_id == "":
            print(f'Used "{default_img_id}"')
            img_id = default_img_id
        img_path = os.path.join(root, img_id + ".jpg")
        if not os.path.isfile(img_path):
            print("Invalid path")
            continue
        txt_path = os.path.join(root, img_id + ".txt")
        with open(txt_path, "r") as f:
            coord_line = f.readlines()[0]
            coords_txt = coord_line[len("center: [") : -2]
            lat, lon = map(float, coords_txt.split(", "))

        # Build index from data in folder "data/" with step 1
        print("Read image")
        img = cv2.imread(img_path)
        plt.imsave("cur.jpg", img)
        # if cv2.waitKey(1) == ord("q"):
        #     break
        print("Create mask")
        mask = create_mask(img)
        print("Search")
        start_time = time.perf_counter()
        # Search for the 10 most similar items by cosine similarity
        # res = alm.search(img, mask, 59.60484108904558, 29.28347628510504, R=30_000, k=10)
        res = alm.search(img, mask, lat, lon, R=30_000, k=10)
        end_time = time.perf_counter()
        print("time:", round(end_time - start_time, 4))
        res = [[lat, lon, "True", ""]] + [
            [lat, lon, "predict", f"{sim=}, {i=}"]
            for i, (lat, lon, sim) in enumerate(res)
        ]

        px.scatter_map(res, 0, 1, 2, hover_name=3, map_style="satellite").show(
            rendered="browser"
        )
    cv2.destroyAllWindows()
