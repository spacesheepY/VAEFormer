import torch
import torch.nn as nn


class Conv2D(nn.Module):
    """
    Basic 2D convolution layer.
    """

    def __init__(self, in_ch, out_ch, kernel=1, stride=1, padding=0):
        super(Conv2D, self).__init__()

        self.conv = nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=kernel, padding=padding, stride=stride)
        # GroupNorm instead of BatchNorm: stable statistics at batch_size=2 and
        # consistent train/eval behavior (BN batch stats were a major source of
        # train/test mismatch at small batches).
        self.bn = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class ResConv(nn.Module):
    """
    Residual double Conv
    """
    def __init__(self, in_ch, out_ch):
        super(ResConv, self).__init__()

        self.shortcut1 = Conv2D(in_ch=in_ch, out_ch=out_ch)
        self.conv1 = Conv2D(in_ch=in_ch, out_ch=out_ch, kernel=3, stride=1, padding=1)

        self.shortcut2 = Conv2D(in_ch=out_ch, out_ch=out_ch)
        self.conv2 = Conv2D(in_ch=out_ch, out_ch=out_ch, kernel=3, stride=1, padding=1)

    def forward(self, x):
        res = self.conv1(x)
        x_out = self.shortcut1(x)
        x = x_out + res
        res = self.conv2(x)
        x_out = self.shortcut2(x)
        x = x_out + res
        return x


class Down(nn.Module):
    """
    Residual Convolution with maxpooling for downsampling.
    """
    def __init__(self, in_ch, out_ch):
        super(Down, self).__init__()

        self.resconv = ResConv(in_ch=in_ch, out_ch=out_ch)
        self.maxpool_conv = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        x = self.resconv(x)
        x = self.maxpool_conv(x)
        return x

class Encoder2D(nn.Module):

    """
    2D image encoder with residual convolution
    channel_list=[16, 32, 64, 128, 256]
    # Input: 1*32*64*64
    16*32*32=>32*16*16=>64*8*8=>128*4*4=>256*2*2
    """

    def __init__(self, in_ch=1, channel_list=None):
        super(Encoder2D, self).__init__()

        if channel_list is None:
            channel_list = [16, 32, 64, 128, 256]
        self.channel_list = channel_list
        self.layers = nn.ModuleList()

        for idx, channel in enumerate(channel_list):
            if idx == 0:
                self.layers.append(Down(in_ch=in_ch, out_ch=channel))
            else:
                self.layers.append(Down(in_ch=channel_list[idx-1], out_ch=channel))

    def forward(self, x):

        out = []
        for layer in self.layers:
            x = layer(x)
            out.append(x)

        return out
