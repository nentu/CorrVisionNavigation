import time

from visual_search import VisualSearch

# Example usage
if __name__ == "__main__":
    import cv2
    from plotly import express as px
    alm = VisualSearch("./data/sim_model_raw_mask_2_inputs.", "./map/")

    # Build index from data in folder "data/" with step 1
    img = cv2.imread("./data/27.jpg")
    start_time = time.perf_counter()
    # Search for the 10 most similar items by cosine similarity
    res = alm.search(img, 59.60484108904558, 29.28347628510504, R=30_000, k=10)
    end_time = time.perf_counter()
    print("time:", end_time - start_time)
    res = [[lat, lon, i, f"{sim=}, {i=}"] for i, (lat, lon, sim) in enumerate(res)]

    px.scatter_map(res, 0, 1, 2, hover_name=3).show(rendered="browser")
