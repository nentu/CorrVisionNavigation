import torch
from torch import nn
import numpy as np
import open_clip
import torchvision
from transformers import AutoProcessor, AutoModelForZeroShotImageClassification
from transformers.models.clip.modeling_clip import CLIPVisionModel
import timm
import torch.nn.functional as F
from models.pd_resnet import pdresnet50
from utils import make_gray


class MyCLIPVisionTransformer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input):
        return self.model(input).pooler_output


class LastOutputProxy(nn.Module):
    def __init__(self, base_model):
        super(LastOutputProxy, self).__init__()
        self.base_model = base_model
        # self.linear1 = nn.Linear(320 * 7 * 7, 2**13, bias=True)
        # self.linear2 = nn.Linear(2**13, 2**8, bias=True)

        # torch.nn.init.xavier_uniform_(self.linear1.weight)
        # torch.nn.init.xavier_uniform_(self.linear1.bias)
        # torch.nn.init.xavier_uniform_(self.linear2.weight)
        # torch.nn.init.xavier_uniform_(self.linear2.bias)

    def forward(self, x):
        y = self.base_model(x)[-1]
        y = y.view(x.size(0), -1)
        # y = torch.nn.ReLU()(y)
        # y = self.linear1(y)
        # y = torch.nn.ReLU()(y)
        # y = self.linear2(y)

        return y


def get_model_rsicd(device):
    preprocess = AutoProcessor.from_pretrained("flax-community/clip-rsicd-v2")
    model = AutoModelForZeroShotImageClassification.from_pretrained(
        "flax-community/clip-rsicd-v2", return_dict=False
    )

    trunk = MyCLIPVisionTransformer(model.vision_model)
    embedder = model.visual_projection
    error = torch.abs(
        model.get_image_features(torch.tensor(np.ones((1, 3, 224, 224))))
        - embedder(trunk(torch.tensor(np.ones((1, 3, 224, 224)))))
    )
    assert torch.sum(error) < 1e-16

    trunk = trunk.to(device=device)
    embedder = embedder.to(device=device)
    input_resolution = list(preprocess.image_processor.crop_size.values())
    transform_shift = np.array(preprocess.image_processor.image_mean)
    transform_scale = np.array(preprocess.image_processor.image_std)

    return trunk, embedder, input_resolution, transform_shift, transform_scale


def get_model_openclip(device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        # "ViT-B-32-quickgelu", pretrained="laion400m_e32"
        # model_name="RN50-quickgelu", pretrained="openai"
        model_name="ViT-B-16-quickgelu",
        pretrained="dfn2b",
    )
    # model = make_vit_grey_input(model)

    model = model.visual
    model = model.float()
    model = model.train()

    input_resolution = model.image_size
    transform_shift = np.array(model.image_mean)
    transform_scale = np.array(model.image_std)

    model = torch.nn.DataParallel(model.to(device=device))

    for params in model.module.parameters():
        if 512 in params.shape:
            continue
        params.requires_grad = False
    assert 1 == len(list(filter(lambda p: p.requires_grad, model.parameters())))

    return model, None, input_resolution, transform_shift, transform_scale


def get_model_geotorch_fmow_resnet50(device):
    trunk = torchvision.models.resnet50()
    trunk.fc = nn.Identity()
    trunk.load_state_dict(
        torch.load("../model/resnet50_sentinel2_rgb_seco-018bf397.pth")
    )

    embedder = None
    print(trunk(torch.tensor(np.ones((1, 3, 224, 224)).astype(np.float32))).shape)

    trunk = trunk.to(device=device)
    input_resolution = 224
    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])

    return trunk, embedder, input_resolution, transform_shift, transform_scale


def get_model_naip_swin(device):
    trunk = torchvision.models.swin_v2_b()
    trunk.load_state_dict(torch.load("../model/aerial_swinb_mi-326d69e1.pth"))
    embedder = None
    print(trunk(torch.tensor(np.ones((1, 3, 256, 256)).astype(np.float32))).shape)

    trunk = trunk.to(device=device)
    input_resolution = 256
    transform_shift = np.array([0.244] * 3)
    transform_scale = np.array([1] * 3)

    return trunk, embedder, input_resolution, transform_shift, transform_scale


# Best
def get_model_original_fmow_resnet50(device, out_dim=256):
    trunk = torchvision.models.resnet50()
    trunk.fc = nn.Identity()

    full_dict = torch.load("../model/experiments/old/moco_tp.pth")["state_dict"]

    model_dict = {
        k[len("module.encoder_q.") :]: v
        for k, v in full_dict.items()
        if "module.encoder_q" in k and ("fc" not in k)
    }

    trunk.load_state_dict(model_dict)
    trunk.fc = torch.nn.Linear(2048, out_dim)
    embedder = None
    print(trunk(torch.tensor(np.ones((1, 3, 224, 224)).astype(np.float32))).shape)

    trunk = trunk.to(device=device)
    input_resolution = 224
    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])

    return trunk, embedder, input_resolution, transform_shift, transform_scale


def get_model_resnet_masked(device, out_dim=256):
    trunk = pdresnet50()
    trunk.fc = torch.nn.Linear(2048, out_dim)
    trunk = make_gray.make_resnet_grey_input(trunk)

    trunk = trunk.to(device=device)

    input_resolution = 224
    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])

    return trunk, None, input_resolution, transform_shift, transform_scale


def get_model_imagenet_resnet50(device, out_dim):
    trunk = torchvision.models.resnet50(
        torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    )

    trunk.fc = torch.nn.Linear(2048, out_dim)
    trunk = trunk.to(device=device)

    input_resolution = 224
    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])

    return trunk, None, input_resolution, transform_shift, transform_scale


def get_model_geotorch_seco_resnet18(device):
    # SENTINEL2_RGB_SECO
    trunk = torchvision.models.resnet18()
    trunk.fc = nn.Identity()
    trunk.load_state_dict(
        torch.load("../model/resnet18_sentinel2_rgb_seco-cefca942.pth")
    )

    embedder = None

    trunk = trunk.to(device=device)
    input_resolution = 224
    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])

    return trunk, embedder, input_resolution, transform_shift, transform_scale


def get_model_eurosat_resnet(device):
    trunk = timm.create_model("hf_hub:cm93/resnet50-eurosat", pretrained=True)
    trunk.fc = nn.Identity()
    embedder = None
    print(trunk(torch.tensor(np.ones((1, 3, 64, 64)).astype(np.float32))).shape)

    trunk = trunk.to(device=device)
    input_resolution = list([224, 224])
    transform_shift = np.array([0.3445, 0.3803, 0.4077])
    transform_scale = np.array([0.0915, 0.0652, 0.0553])

    return trunk, embedder, input_resolution, transform_shift, transform_scale


def get_model_eurosat(device):
    preprocess = AutoProcessor.from_pretrained("flax-community/clip-rsicd-v2")
    model = CLIPVisionModel.from_pretrained("tanganke/clip-vit-base-patch32_eurosat")

    trunk = MyCLIPVisionTransformer(model.vision_model)
    embedder = None
    print(trunk(torch.tensor(np.ones((1, 3, 224, 224)))).shape)

    trunk = trunk.to(device=device)
    input_resolution = list(preprocess.image_processor.crop_size.values())
    transform_shift = np.array(preprocess.image_processor.image_mean)
    transform_scale = np.array(preprocess.image_processor.image_std)

    return trunk, embedder, input_resolution, transform_shift, transform_scale


def get_model_land_cover_seg(device):
    trunk = torch.load(
        open(
            "../model/trained_landcover_unet_efficientnet-b0_epochs18_patch512_batch16.pth",
            "rb",
        ),
        weights_only=False,
    ).encoder
    embedder = None
    trunk = LastOutputProxy(trunk)
    trunk = trunk.to(device=device)

    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])
    return trunk, embedder, 224, transform_shift, transform_scale


def get_model_flair_resnet(device):
    model_path = "../model/FLAIR-INC_rgb_12cl_resnet34-unet_weights.pth"
    state_dict = torch.load(open(model_path, "rb"))
    trunk = torchvision.models.resnet34()
    trunk.fc = torch.nn.Identity()
    assert trunk.load_state_dict(
        {
            k[len("model.seg_model.encoder.") :]: v
            for k, v in state_dict.items()
            if "encoder" in k
        }
    )
    trunk = trunk.to(device=device)

    transform_shift = np.array([0.485, 0.456, 0.406])
    transform_scale = np.array([0.229, 0.224, 0.225])
    return trunk, None, 224, transform_shift, transform_scale
