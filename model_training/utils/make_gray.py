import torch


# Make gray
def make_conv_grey_scale(conv):
    assert isinstance(conv, torch.nn.modules.conv.Conv2d), f"{type(conv)}"

    new_weights = torch.sum(conv.weight, dim=1, keepdim=True)

    conv.weight.data = new_weights
    conv.in_channels = 1

    return conv


def make_vit_grey_input(model):
    conv = list(model.modules())[1]
    list(model.modules())[1] = make_conv_grey_scale(conv)
    return model


def make_resnet_grey_input(model):
    conv = dict(model.named_modules())["conv1"]
    dict(model.named_modules())["conv1"] = make_conv_grey_scale(conv)
    return model


def make_efficientnet_grey_input(model):
    conv = dict(model.named_modules())["base_model._conv_stem"]
    dict(model.named_modules())["base_model._conv_stem"] = make_conv_grey_scale(conv)
    return model
