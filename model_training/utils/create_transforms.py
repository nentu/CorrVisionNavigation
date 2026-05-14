import torchvision.transforms.v2 as v2
import albumentations as A
import cv2
import numpy as np
from augmentation.PyrEE import EdgeEnhancementPyramidLvl, EdgeEnhancementPyramid
from augmentation.tv_augmentation import TvLikeAlbWrapper
from utils.augmentation import oneof_aug, get_value_ranges, Int8Normalize
from ellipse_aug_sharp import EllipseAugmentation

r_seed = 42

eep_oneof = oneof_aug(
    EdgeEnhancementPyramid,
    {
        "scale_factor": get_value_ranges(0.8, 2, 3),
        "gamma": get_value_ranges(1, 1, 3),
    },
    p=0.5,
)


def get_rotation_aug(rotation_val):
    return oneof_aug(
        lambda rotation: A.Affine(
            rotate=(rotation[1] / 2, rotation[0] / 2), p=1, fill=0
        ),
        {
            "rotation": get_value_ranges(-rotation_val / 2, rotation_val / 2, 4),
        },
        p=1,
    )


def get_transforms(input_resolution, transform_shift, transform_scale):
    denormalize = v2.Normalize(
        mean=-transform_shift / transform_scale, std=1 / transform_scale
    )

    rotation = 20
    shift_r = 1 / 2

    train_head = [
        TvLikeAlbWrapper(
            shift_scale_range=(-shift_r, shift_r),
            yaw_diff_range=(-rotation, rotation),
            roll_pitch_diff_range=(-2, 2),
            scaleRat_range=(0, 1e-2),
            p=1,
        )
    ]

    tail = [
        Int8Normalize(),
        A.ToFloat(),
        A.Normalize(mean=transform_shift, std=transform_scale, max_pixel_value=1.0),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=1.0),
        A.ToGray(1, method="average", p=1),
    ]
    train_tail = [
        EllipseAugmentation(
            center_x=(0.4, 0.6),  # случайная позиция центра по X
            center_y=(0.4, 0.6),  # случайная позиция центра по Y
            rotation_angle=(-180, 180),  # Случайный угол поворота
            ellipse1_axes=((30, 70), (30, 70)),  # Случайные размеры первого эллипса
            ellipse2_axes=((30, 70), (30, 70)),  # Случайные размеры второго эллипса
            ellipse1_angle=(0, 0),  # Случайный дополнительный угол
            ellipse2_angle=(0, 0),
            sharpness=(0, 1.5),  # Случайная острота от 0.5 до 1.0
            p=0.5,
        ),
    ] + tail
    # Set the image transforms
    train_query_transform = A.Compose(
        train_head
        + [
            A.OneOf(
                [
                    eep_oneof,
                    oneof_aug(
                        A.HueSaturationValue,
                        {
                            "hue_shift_limit": get_value_ranges(-80, 50, 10),
                            "sat_shift_limit": get_value_ranges(-80, 50, 10),
                            "val_shift_limit": get_value_ranges(-80, 50, 10),
                        },
                        p=0.5,
                    ),
                ],
                p=1,
            ),
        ]
        + train_tail,
        seed=r_seed,
        additional_targets={"ellipse_mask": "mask"},
        is_check_shapes=False,
    )

    # train_query_transform = A.Compose(
    #     train_head + train_tail,
    #     seed=r_seed
    # )

    train_ref_transform = A.Compose(
        train_head
        + [
            A.OneOf(
                [
                    eep_oneof,
                ],
                p=1,
            ),
        ]
        + train_tail,
        seed=r_seed,
        additional_targets={"ellipse_mask": "mask"},
        is_check_shapes=False,
    )

    # train_ref_transform = A.Compose(
    #     train_head + train_tail,
    #     seed=r_seed
    # )

    train_ukrain_transform = A.Compose(
        train_head
        + [
            A.Downscale(
                scale_range=[0.7, 1],
                interpolation_pair={
                    "upscale": cv2.INTER_AREA,
                    "downscale": cv2.INTER_AREA,
                },
                p=0.5,
            ),
            A.OneOf(
                [
                    eep_oneof,
                    oneof_aug(
                        A.HueSaturationValue,
                        {
                            "hue_shift_limit": get_value_ranges(-40, 50, 10),
                            "sat_shift_limit": get_value_ranges(-40, 50, 10),
                            "val_shift_limit": get_value_ranges(-40, 50, 10),
                        },
                        p=0.5,
                    ),
                ],
                p=1,
            ),
        ]
        + train_tail,
        seed=r_seed,
        additional_targets={"ellipse_mask": "mask"},
        is_check_shapes=False,
    )

    # train_ukrain_transform = A.Compose(
    #     train_head + train_tail,
    #     seed=r_seed
    # )

    fmow_transform = A.Compose(
        train_head
        + [
            Int8Normalize(),
            A.OneOf(
                [
                    oneof_aug(
                        EdgeEnhancementPyramidLvl,
                        {
                            "scale_factor_lvl_1": get_value_ranges(1.6, 2.3, 3),
                            "scale_factor_lvl_2": get_value_ranges(1.2, 2.1, 3),
                            "scale_factor_lvl_3": get_value_ranges(1.1, 2, 3),
                            "gamma": get_value_ranges(0.5, 2, 4),
                        },
                        p=4,
                    ),
                    A.OneOf(
                        [
                            oneof_gamma(50, 115, 4),
                            oneof_bright(-0.09, 0.1, 3),
                            oneof_contrast(0, 0.2, 2),
                        ],
                        p=1,
                    ),
                ],
                p=0.8,
            ),
        ]
        + train_tail,
        seed=r_seed,
        additional_targets={"ellipse_mask": "mask"},
        is_check_shapes=False,
    )

    # fmow_transform = A.Compose(
    #     train_head + train_tail,
    #     seed=r_seed
    # )

    michigan_ref_transform = A.Compose(tail, seed=r_seed)
    michigan_qur_transform = A.Compose(
        [
            TvLikeAlbWrapper(
                shift_scale_range=(0, 0),
                yaw_diff_range=(0, 0),
                roll_pitch_diff_range=(0, 0),
                scaleRat_range=(0, 0),
                p=1,
            )
        ]
        + tail,
        seed=r_seed,
    )

    val_transform = A.Compose(tail, seed=r_seed)
    val_query_transform = A.Compose(tail, seed=r_seed)

    return (
        train_query_transform,
        train_ref_transform,
        train_ukrain_transform,
        # pastis_transform,
        val_transform,
        val_query_transform,
        fmow_transform,
        michigan_ref_transform,
        michigan_qur_transform,
        denormalize,
    )


def oneof(augment, start, stop, count, p=1, r=None):
    if (abs(start) + abs(stop)) / 2 < 10:
        dtype = np.float32
    else:
        dtype = np.int32
    if r is None:
        r = (abs(start - stop) / count) * 0.8
    value_list = np.linspace(start, stop, count, dtype=dtype)
    return A.OneOf(
        [augment(v, r) for v in value_list],
        p=p,
    )


def oneof_gamma(start=70, stop=170, count=3, p=1, r=5):
    return oneof(
        lambda g, r: A.RandomGamma((g - r, g + r)),
        start,
        stop,
        count,
        p,
        r,
    )


def oneof_bright(start=-0.3, stop=0.1, count=3, p=1, r=0.04):
    return oneof(
        lambda b, r: A.RandomBrightnessContrast(
            brightness_limit=(b - r, b + r), contrast_limit=(-r, r), p=1
        ),
        start,
        stop,
        count,
        p,
        r,
    )


def oneof_contrast(start=-0.5, stop=0.3, count=3, p=1, r=0.02):
    return oneof(
        lambda c, r: A.RandomBrightnessContrast(
            brightness_limit=(-r, +r), contrast_limit=(c - r, c + r), p=1
        ),
        start,
        stop,
        count,
        p,
        r,
    )
