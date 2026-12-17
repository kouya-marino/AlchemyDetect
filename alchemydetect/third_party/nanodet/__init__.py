"""The parts of NanoDet that NanoDet-Plus models need. See README.md in this folder."""

import copy

import torch
import torch.nn as nn

from .backbone import ShuffleNetV2
from .head import NanoDetPlusHead, SimpleConvHead
from .neck import GhostPAN
from .transforms import Pipeline, stack_batch_img, warp_boxes

__all__ = ["NanoDetPlus", "Pipeline", "stack_batch_img", "warp_boxes"]

# Backbone width -> channels of its three outputs, and of the neck and head
_WIDTHS = {"1.0x": ([116, 232, 464], 96), "1.5x": ([176, 352, 704], 128)}
_STRIDES = [8, 16, 32, 64]


class NanoDetPlus(nn.Module):
    """NanoDet-Plus-m with the settings of the original config files.

    ``aux_fpn`` and ``aux_head`` only help to assign the labels in training.
    """

    def __init__(self, width, num_classes, detach_epoch=10):
        super().__init__()
        in_channels, channels = _WIDTHS[width]
        self.backbone = ShuffleNetV2(model_size=width, out_stages=[2, 3, 4], activation="LeakyReLU")
        self.fpn = GhostPAN(
            in_channels=in_channels,
            out_channels=channels,
            kernel_size=5,
            num_extra_level=1,
            use_depthwise=True,
            activation="LeakyReLU",
        )
        self.head = NanoDetPlusHead(
            num_classes=num_classes,
            loss={
                "loss_qfl": {"beta": 2.0, "loss_weight": 1.0},
                "loss_dfl": {"loss_weight": 0.25},
                "loss_bbox": {"loss_weight": 2.0},
            },
            input_channel=channels,
            feat_channels=channels,
            stacked_convs=2,
            kernel_size=5,
            strides=_STRIDES,
            reg_max=7,
            activation="LeakyReLU",
        )
        self.aux_fpn = copy.deepcopy(self.fpn)
        self.aux_head = SimpleConvHead(
            num_classes=num_classes,
            input_channel=channels * 2,
            feat_channels=channels * 2,
            stacked_convs=4,
            strides=_STRIDES,
            activation="LeakyReLU",
            reg_max=7,
        )
        self.detach_epoch = detach_epoch
        self.epoch = 0

    def forward(self, images):
        return self.head(self.fpn(self.backbone(images)))

    def forward_train(self, batch):
        """Return (loss, parts of the loss) for a batch with ``img`` and the labelled boxes."""
        features = self.backbone(batch["img"])
        fpn_features = self.fpn(features)
        detach = self.epoch >= self.detach_epoch
        aux_features = self.aux_fpn([f.detach() for f in features] if detach else features)
        both = [
            torch.cat([f.detach() if detach else f, aux], dim=1) for f, aux in zip(fpn_features, aux_features)
        ]
        return self.head.loss(self.head(fpn_features), batch, aux_preds=self.aux_head(both))
