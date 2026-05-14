from dataset.AreaDataset import AreaDataset
from dataset.FMoWDataset import FMoWDataset
from torch.utils.data import ConcatDataset
from tqdm import tqdm
import os
import cv2
import numpy as np
from copy import deepcopy

dataset_root = "/home/artem/Documents/relocation/dataset/"


def ref_img_list():
    return [
        cv2.imread(os.path.join(dataset_root, "begunizi_dataset", "1", "42_51.jpg"))
    ]


def quer_img_list():
    return [
        cv2.imread(
            os.path.join(dataset_root, "!validate", "begunizi", "1", "42_51_188.jpg")
        )
    ]


def get_Michigan_list(dataset_root):
    area_list = [10, 18, 43, 31, 39, 33, 14, 11, 59]
    area_list = [f"area_{i}" for i in area_list]
    return [os.path.join("Michigan_dataset", i, "") for i in area_list], area_list


def get_n_item(list, n, tensor_to_img):
    return [
        np.uint8(tensor_to_img(list[img_id][0]))
        for img_id in np.random.choice(range(len(list)), n, False)
    ]


empty_dataset_path = os.path.join(dataset_root, "empty/")


def read_michigan(transform, root, area_list, mpp, read_idx_list: set = None):
    _area_list = area_list.copy()
    _dataset = AreaDataset(transform, green_mask=False)
    if read_idx_list is not None:
        for i in range(len(_area_list)):
            if i not in read_idx_list:
                _area_list[i] = ""
    for area_name in _area_list:
        new_are_path = ""
        if area_name != "":
            area_root = os.path.join(root, area_name)
            cov_name = [i for i in os.listdir(area_root) if f"_{mpp}_" in i][0]
            new_are_path = area_root + f"/{cov_name}/"
        else:
            new_are_path = empty_dataset_path
        _dataset.add_area_path(new_are_path, need_validation=False)

    _dataset.set_id_list(False)
    return _dataset


def create_dataset(
    transform,
    dataset_dir_list,
    step=1,
    round_to_step=False,
    regex_valid=r"^(?!_)",
    img_min_value=0,
    need_shuffle=True,
    **kargs,
):
    dataset = AreaDataset(
        transform,
        step,
        round_to_step,
        regex_valid,
        img_min_value=img_min_value,
        need_shuffle=need_shuffle,
        **kargs,
    )

    for area_path in dataset_dir_list:
        filter_function = None
        if not isinstance(area_path, str):
            filter_function = area_path[1]
            area_path = area_path[0]

        area_path = dataset_root + area_path
        dataset.add_area_path(
            area_path, need_validation=False, filter_function=filter_function
        )

    dataset.set_id_list(False)
    return dataset


def create_datasets(
    train_query_transform,
    train_ref_transform,
    train_ukrain_transform,
    val_transform,
    val_query_transform,
    fmow_transform,
    michigan_ref_transform,
    michigan_qur_transform,
):
    fmow_dataset = FMoWDataset(transform=fmow_transform, need_shuffle=0.8)
    valid_reference_dataset_unseen = create_dataset(
        val_transform,
        dataset_dir_list=[
            [
                "begunizi_dataset/",
                lambda path, coord_x, coord_y: 56 > coord_x >= 15,
            ],
        ],
    )

    valid_reference_dataset_5km = create_dataset(
        val_transform,
        dataset_dir_list=["begunizi_5_km_dataset/"],
    )

    valid_reference_dataset_500m = create_dataset(
        val_transform,
        dataset_dir_list=[
            [
                "begunizi_500m_dataset/",
                lambda path, coord_x, coord_y: 75 > coord_y,
            ],
        ],
    )

    valid_reference_dataset_500m_renorm = create_dataset(
        val_transform,
        dataset_dir_list=[
            [
                "begunizi_500m_norm_dataset/",
                lambda path, coord_x, coord_y: 75 > coord_y,
            ],
        ],
    )

    valid_reference_dataset = create_dataset(
        val_transform,
        dataset_dir_list=["begunizi_dataset/"],
    )

    valid_reference_dataset_replic = create_dataset(
        val_transform,
        dataset_dir_list=["begunizi_dataset/"],
    )
    valid_reference_dataset_berdiansk = create_dataset(
        val_transform,
        dataset_dir_list=["berdiansk_dataset/"],
    )

    valid_query_dataset_berdiansk = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/berdiansk/",
        ],
        need_shuffle=False,
    )

    valid_reference_dataset_kapyar = create_dataset(
        val_transform,
        dataset_dir_list=["kapyer_dataset/"],
    )

    valid_reference_dataset_kapyar_sat = create_dataset(
        val_transform,
        dataset_dir_list=["kapyer_sat_dataset/"],
    )

    valid_reference_dataset_kapyar_ros = create_dataset(
        val_transform,
        dataset_dir_list=["kapyer_ros_dataset/"],
    )

    valid_query_dataset_kapyar = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/kapyar/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_kapyar_sat = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/kapyar_sat/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_kapyar_oct_sat = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/kapyar_oct_sat/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_kapyar_oct_ros = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/kapyar_oct_ros/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_kapyar_oct_ros_down = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/kapyar_oct_ros_down/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_kapyar_oct_ros_up = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/kapyar_oct_ros_up/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_unseen = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/begunizi/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_unseen_5km = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/begunizi_5km/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_unseen_500m = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/begunizi_500m/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_unseen_500m_down = create_dataset(
        val_query_transform,
        dataset_dir_list=["!validate/begunizi_500m_down/"],
        need_shuffle=False,
    )

    valid_query_dataset_unseen_500m_up = create_dataset(
        val_query_transform,
        dataset_dir_list=["!validate/begunizi_500m_up/"],
        need_shuffle=False,
    )

    valid_query_full = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/begunizi_full_no_water/",
        ],
        need_shuffle=False,
    )

    valid_query_replic = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/begunizi_replic/",
        ],
        need_shuffle=False,
    )
    valid_query_winter = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/beginizi_winter/",
        ],
        need_shuffle=False,
    )

    valid_query_dataset_1_level = create_dataset(
        val_query_transform,
        dataset_dir_list=[
            "!validate/begunizi/",
        ],
        regex_valid="^1$",
        need_shuffle=False,
    )

    michigan_path_list, michigan_name_list = get_Michigan_list(dataset_root)
    train_query_dataset = create_dataset(
        transform=train_query_transform,
        regex_valid="_2_",
        dataset_dir_list=[
            [
                i,
                lambda path, x, y: x > 0 and y > 0 and x < 9 and y < 9,
            ]
            for i in michigan_path_list[: len(michigan_path_list)]
        ],
        query_img=quer_img_list(),  # get_n_item(valid_query_dataset_unseen, 1, tensor_to_img),
        ref_img=ref_img_list(),  # get_n_item(valid_reference_dataset_unseen, 1, tensor_to_img),
        img_min_value=1,
        green_mask=False
    )

    train_ref_dataset = create_dataset(
        transform=train_ref_transform,
        regex_valid="_10_",
        dataset_dir_list=[
            [
                i,
                lambda path, x, y: x > 0 and y > 0 and x < 9 and y < 9,
            ]
            for i in michigan_path_list[: len(michigan_path_list)]
        ],
        query_img=quer_img_list(),  # get_n_item(valid_query_dataset_unseen, 1, tensor_to_img),
        ref_img=ref_img_list(),  # get_n_item(valid_reference_dataset_unseen, 1, tensor_to_img),
        img_min_value=1,
        green_mask=False
    )

    train_ukrain_dataset = create_dataset(
        transform=train_ukrain_transform,
        dataset_dir_list=["ukraine_dataset/"],
        query_img=quer_img_list(),  # get_n_item(valid_query_dataset_unseen, 1, tensor_to_img),
        ref_img=ref_img_list(),  # get_n_item(valid_reference_dataset_unseen, 1, tensor_to_img),
        img_min_value=1,
        green_mask=False
    )

    # test_dataset = create_dataset(
    #     transform=train_query_transform,
    #     dataset_dir_list=[michigan_path_list[0]],
    #     query_img=quer_img_list(),  # get_n_item(valid_query_dataset_unseen, 1, tensor_to_img),
    #     ref_img=ref_img_list(),  # get_n_item(valid_reference_dataset_unseen, 1, tensor_to_img),
    # )

    # test_dataset_2_map = create_dataset(
    #     transform=train_query_transform,
    #     dataset_dir_list=[michigan_path_list[0]],
    #     regex_valid="_0",
    #     query_img=quer_img_list(),  # get_n_item(valid_query_dataset_unseen, 1, tensor_to_img),
    #     ref_img=ref_img_list(),  # get_n_item(valid_reference_dataset_unseen, 1, tensor_to_img),
    # )

    # valid_dataset = create_dataset(
    #     transform=train_query_transform,
    #     dataset_dir_list=[michigan_path_list[-1]],
    #     query_img=quer_img_list(),  # get_n_item(valid_query_dataset_unseen, 1, tensor_to_img),
    #     ref_img=ref_img_list(),  # get_n_item(valid_reference_dataset_unseen, 1, tensor_to_img),
    # )

    test_ref_michigan = read_michigan(
        michigan_ref_transform,
        "/home/artem/Documents/relocation/dataset/Michigan_test_ref_dataset/",
        michigan_name_list,
        10,
        set(range(len(michigan_name_list) // 2)),
    )

    test_qur_michigan = read_michigan(
        michigan_qur_transform,
        "/home/artem/Documents/relocation/dataset/Michigan_test_qur_dataset/",
        michigan_name_list,
        2,
        set(range(len(michigan_name_list) // 2)),
    )

    assert (
        len(set(test_qur_michigan.label_list) - set(test_ref_michigan.label_list)) == 0
    )

    val_ref_michigan = read_michigan(
        michigan_ref_transform,
        "/home/artem/Documents/relocation/dataset/Michigan_test_ref_dataset/",
        michigan_name_list,
        10,
        set(range(len(michigan_name_list) // 2, len(michigan_name_list))),

    )

    val_qur_michigan = read_michigan(
        michigan_qur_transform,
        "/home/artem/Documents/relocation/dataset/Michigan_test_qur_dataset/",
        michigan_name_list,
        2,
        set(range(len(michigan_name_list) // 2, len(michigan_name_list))),

    )

    assert len(set(val_qur_michigan.label_list) - set(val_ref_michigan.label_list)) == 0

    assert len(
        set(valid_query_dataset_unseen.label_list).intersection(
            set(valid_reference_dataset_unseen.label_list)
        )
    ) == len(set(valid_query_dataset_unseen.label_list)), (
        f"{len(set(valid_query_dataset_unseen.label_list).intersection(set(valid_reference_dataset_unseen.label_list)))} != {len(set(valid_query_dataset_unseen.label_list))}"
    )

    train_dataset = ConcatDataset(
        [
            train_query_dataset,
            train_ref_dataset,
            train_ukrain_dataset,
            fmow_dataset,
        ]
    )

    return train_dataset, {
        # "test": test_dataset, #michigan
        # "test_2_map": test_dataset_2_map, #michigan
        "train": train_dataset,  # michigan + ukraine + fmow
        # "val": valid_dataset, #michigan
        "val_ref_500m": valid_reference_dataset_500m,
        "val_ref_500m_renorm": valid_reference_dataset_500m_renorm,
        "val_ref": valid_reference_dataset,
        "val_ref_5km": valid_reference_dataset_5km,
        "val_query_unseen_500m": valid_query_dataset_unseen_500m,
        "val_query_unseen_500m_down": valid_query_dataset_unseen_500m_down,
        "val_query_unseen_500m_up": valid_query_dataset_unseen_500m_up,
        "val_query_replic": valid_query_replic,
        "val_query_winter": valid_query_winter,
        "val_query_unseen": valid_query_dataset_unseen,
        "val_query_unseen_5km": valid_query_dataset_unseen_5km,
        "val_query_1_level": valid_query_dataset_1_level,
        "val_ref_kapyar": valid_reference_dataset_kapyar,
        "val_ref_kapyar_sat": valid_reference_dataset_kapyar_sat,
        "val_ref_kapyar_ros": valid_reference_dataset_kapyar_ros,
        "val_query_kapyar_sat": valid_query_dataset_kapyar_sat,
        "val_query_kapyar_oct_sat": valid_query_dataset_kapyar_oct_sat,
        "val_query_kapyar_oct_ros": valid_query_dataset_kapyar_oct_ros,
        "val_query_kapyar_oct_ros_down": valid_query_dataset_kapyar_oct_ros_down,
        "val_query_kapyar_oct_ros_up": valid_query_dataset_kapyar_oct_ros_up,
        "val_ref_berdiansk": valid_reference_dataset_berdiansk,
        "val_query_berdiansk": valid_query_dataset_berdiansk,
        "test_ref_michigan": test_ref_michigan,
        "test_qur_michigan": test_qur_michigan,
        "val_ref_michigan": val_ref_michigan,
        "val_qur_michigan": val_qur_michigan,
        "fmow_dataset": fmow_dataset,
    }
