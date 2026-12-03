"""Conditional GAN models for the discriminator ablation."""

import torch
from torch import nn
from torch.nn import functional as F

from train_cbn import ConditionalGenerator, dcgan


class ConditionalDiscriminator(nn.Module):
    """Score an image and its supplied class label with one real/fake logit."""

    def __init__(self, backbone, n_classes):
        super().__init__()
        self.model = backbone
        self.n_classes = n_classes

        rgb_layer = backbone[0]
        first = nn.Conv2d(
            rgb_layer.in_channels + n_classes,
            rgb_layer.out_channels,
            rgb_layer.kernel_size,
            stride=rgb_layer.stride,
            padding=rgb_layer.padding,
            bias=False,
        )
        with torch.no_grad():
            first.weight[:, :rgb_layer.in_channels].copy_(rgb_layer.weight)
            nn.init.normal_(first.weight[:, rgb_layer.in_channels:], 0.0, 0.02)
        self.model[0] = first

    def forward(self, rgb, labels):
        one_hot = F.one_hot(labels, self.n_classes).to(dtype=rgb.dtype)
        label_maps = one_hot[:, :, None, None].expand(-1, -1, *rgb.shape[-2:])
        return self.model(torch.cat((rgb, label_maps), dim=1))


def make_ablation_models(n_classes, *, conditional_batch_norm=False, condition_discriminator=False):
    """Build a conditional generator with an image-only or class-conditioned D."""
    generator_backbone, discriminator = dcgan()
    generator = ConditionalGenerator(generator_backbone, n_classes, conditional_batch_norm)
    if condition_discriminator:
        discriminator = ConditionalDiscriminator(discriminator, n_classes)
    return generator, discriminator
