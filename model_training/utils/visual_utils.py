import numpy as np
import plotly.express as px
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
import torch
import torchvision.transforms.v2 as v2
from matplotlib import pyplot as plt

denormalize = None
label_to_coord = None


def tensor_to_img(img):
    # return v2.ToImage()(denormalize(img))
    simple_torch_transorm = v2.Compose(
        [v2.ToImage(), v2.ToDtype(torch.float32, scale=False)]
    )
    denorm_img = denormalize(simple_torch_transorm(img[0][None, :, :])).numpy() * 255
    return np.transpose(np.clip(denorm_img, 0, 255), [1, 2, 0]).astype(np.int32)


def display_dataset(dataset, coord_cnt=3, area_id=0):
    if isinstance(dataset, torch.utils.data.ConcatDataset):
        # n = 0
        label_list = list()
        for cur_dataset in dataset.datasets:
            # n += len(dataset.area_map_list[area_id])
            label_list += list(cur_dataset.label_list)
        # n = sum([ for i in train_dataset.datasets])
        # label_list = np.concatenate([i.label_list for i in train_dataset.datasets])
    else:
        n = len(dataset.area_map_list[area_id])
        label_list = dataset.label_list
    n = 5  # min(n, 10)
    label_list_ids = np.random.choice(len(label_list), coord_cnt, False)

    _, axis = plt.subplots(coord_cnt, n, figsize=(n * 5, coord_cnt * 5))
    for i, label_id in enumerate(label_list_ids):
        x = 0
        for i_label, cur_label in enumerate(label_list):
            if label_list[label_id] == cur_label:
                tensor = dataset[i_label][0]
                show_img = tensor_to_img(tensor)
                if n > 1:
                    cur_axis = axis[i][x]
                else:
                    cur_axis = axis[i]
                cur_axis.imshow(show_img)
                cur_axis.set_title(label_to_coord(cur_label))
                x += 1
                if x == n:
                    break
    plt.show()
    if isinstance(dataset, torch.utils.data.ConcatDataset):
        for d in dataset.datasets:
            print(d.print_info())
    else:
        print(dataset.print_info())


def visual_items_polygons(bbox, item_list):
    coordinates = [
        [bbox[0], bbox[1], 0],
        [bbox[0], bbox[3], 0],
        [bbox[2], bbox[3], 0],
        [bbox[2], bbox[1], 0],
        [bbox[0], bbox[1], 0],
    ]
    for i, item in enumerate(item_list):
        coordinates += [j + [i + 1] for j in item.geometry["coordinates"][0]]
    coordinates = np.array(coordinates)

    fig = px.line_map(coordinates, lat=1, lon=0, color=2)

    fig.show()


def get_polygon(item):
    return Polygon(item.geometry["coordinates"][0])


def smallest_polygon_set(rectangle, polygons):
    """
    Find the smallest set of polygons that covers a given rectangular area.

    Args:
    rectangle (list): A list of four coordinates (x1, y1, x2, y2) representing the rectangular area.
    polygons (list): A list of lists of vertex coordinates representing the polygons.

    Returns:
    list: A list of polygons that covers the rectangular area.
    """
    rect = box(*rectangle)

    if len(polygons.values()) == 0:
        return None
    union = next(iter(polygons.values()))

    for id, pol in polygons.items():
        union = pol.union(union)

    if not union.contains(rect):
        return None

    selected_polygons = []

    while rect.area > 0:
        next_polygon = max(polygons.items(), key=lambda p: p[1].intersection(rect).area)
        selected_polygons.append(next_polygon)

        diff = rect.difference(next_polygon[1])
        rect = rect.intersection(diff)

    return selected_polygons
