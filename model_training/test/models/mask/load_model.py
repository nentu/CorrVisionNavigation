import sys

sys.path.append("..")

import torch
from torch import nn
import numpy as np
from model_storage import get_model_resnet_masked
import os

from utils.make_gray import make_resnet_grey_input

model_root = "/home/artem/Documents/relocation/model"


def get_trunk_embedder(device):
    embedder = None
    trunk, _, input_resolution, transform_shift, transform_scale = (
        get_model_resnet_masked(device, 256)
    )

    f = open(os.path.join(model_root, "masked_resnet_500.pth"), "rb")

    trunk.load_state_dict(torch.load(f, map_location=device))

    return trunk, embedder, input_resolution, transform_shift, transform_scale
