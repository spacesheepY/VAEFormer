import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3D(nn.Module):
    """
    Basic 3D convolution layer.
    """

    def __init__(self, in_ch, out_ch, kernel=(1, 1, 1), stride=1, padding=(0,0,0), activation='ReLU'):
        super(Conv3D, self).__init__()

        self.conv = nn.Conv3d(in_channels=in_ch, out_channels=out_ch, kernel_size=kernel, padding=padding, stride=stride)
        # GroupNorm instead of BatchNorm: stable statistics at batch_size=2 and
        # consistent train/eval behavior.
        self.bn = nn.GroupNorm(
            num_groups=min(8, out_ch),
            num_channels=out_ch,
        )
        if activation == "ReLU":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "sigmoid":
            self.activation = nn.Sigmoid()
        elif activation == "GELU":
            self.activation = nn.GELU()
        else:
            raise ValueError("Unknown Activation Function!!!")

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x


class ResConv3D(nn.Module):
    """
    Residual double Conv3D
    """

    def __init__(self, in_ch, out_ch):
        super(ResConv3D, self).__init__()

        self.shortcut1 = Conv3D(in_ch=in_ch, out_ch=out_ch)
        self.conv1 = Conv3D(in_ch=in_ch, out_ch=out_ch, kernel=(3, 3, 3), stride=1, padding=(1,1,1))

        self.shortcut2 = Conv3D(in_ch=out_ch, out_ch=out_ch)
        self.conv2 = Conv3D(in_ch=out_ch, out_ch=out_ch, kernel=(3, 3, 3), stride=1, padding=(1,1,1))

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
    3D Residual Convolution with maxpooling for downsampling.
    """

    def __init__(self, in_ch, out_ch):
        super(Down, self).__init__()

        self.conv = ResConv3D(in_ch=in_ch, out_ch=out_ch)
        self.maxpool_conv = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.maxpool_conv(x)
        return x


class Up(nn.Module):
    """Artifact-resistant 3-D resize-convolution upsampler.

    Channel projection is performed at low resolution to keep the memory and
    FLOP cost practical.  Trilinear interpolation then creates an even 2x grid,
    and a 3x3x3 convolution learns local high-resolution refinement.  Unlike a
    stride-2 transposed convolution, every output voxel follows the same
    sampling path, so there is no odd/even overlap imbalance.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()

        groups = min(8, out_ch)
        while out_ch % groups != 0:
            groups -= 1

        self.channel_proj = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=groups, num_channels=out_ch),
            nn.SiLU(inplace=True),
        )
        self.spatial_refine = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=groups, num_channels=out_ch),
            nn.SiLU(inplace=True),
        )
        self.resconv = ResConv3D(in_ch=out_ch, out_ch=out_ch)

    def forward(self, x):
        x = self.channel_proj(x)
        x = F.interpolate(
            x, scale_factor=2.0, mode="trilinear", align_corners=False
        )
        x = self.spatial_refine(x)
        return self.resconv(x)


class Encoder3D(nn.Module):

    """ 3D image encoder with residual convolution """

    def __init__(self, z_size=1024, in_ch=1, out_ch=2**8):
        super(Encoder3D, self).__init__()

        # Input: 1*32*64*64
        self.conv = nn.Sequential(Down(in_ch=in_ch, out_ch=out_ch // 2**4), # 16*32*32*32
                                  Down(in_ch=out_ch // 2**4, out_ch=out_ch // 2**3), # 32*16*16*16
                                  Down(in_ch=out_ch // 2**3, out_ch=out_ch // 2**2), # 64*8*8*8
                                  Down(in_ch=out_ch // 2**2, out_ch=out_ch // 2), # 128*4*4*4
                                  Down(in_ch=out_ch // 2, out_ch=out_ch), # 256*2*2*2
                                  )

        self.shape = torch.tensor([256, 2, 2, 2])
        self.conv_out_size = torch.prod(self.shape).numpy()
        self.fn_out_size = int(self.conv_out_size / 2)

        self.fc = nn.Sequential(nn.Linear(in_features= self.conv_out_size,
                                          out_features=self.fn_out_size),
                                nn.LayerNorm(normalized_shape=self.fn_out_size),
                                nn.ReLU(True))
        # two linear to get the mu vector and the diagonal of the log_variance
        self.l_mu = nn.Linear(in_features=self.fn_out_size, out_features=z_size)
        self.l_var = nn.Linear(in_features=self.fn_out_size, out_features=z_size)
        # Dual-latent mode: a second latent head (z2) for the soft-tissue
        # decoder; the first head (z1) drives the bone decoder.
        self.l_mu2 = nn.Linear(in_features=self.fn_out_size, out_features=z_size)
        self.l_var2 = nn.Linear(in_features=self.fn_out_size, out_features=z_size)

    def forward(self, x):

        """
        :param ten: input image
        :return: mu: mean value
        :return: logvar: log of variance for numerical stability
        """

        x = self.conv(x)
        x = x.view(len(x), -1)
        x = self.fc(x)
        mu = self.l_mu(x)
        logvar = self.l_var(x)
        return mu, logvar, self.l_mu2(x), self.l_var2(x)


class SENet(nn.Module):
    def __init__(self, in_channel, reduction_ratio=1):
        super(SENet, self).__init__()
        self.globalAvgPool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Linear(in_features=in_channel, out_features=round(in_channel.numpy()/reduction_ratio))
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_features=round(in_channel.numpy()/reduction_ratio), out_features=in_channel)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.globalAvgPool(x)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        out = out.view(out.size(0), out.size(1), 1, 1, 1)
        out = out * x
        return out


class DecoderPlus(nn.Module):

    """ VAE-based decoder"""

    def __init__(self, z_size, shape):
        super(DecoderPlus, self).__init__()

        self.shape = shape
        self.size = int(torch.prod(shape).numpy())
        self.fc = nn.Sequential(nn.Linear(in_features=z_size, out_features=self.size),
                                nn.LayerNorm(normalized_shape=self.size),
                                nn.ReLU(True))

        self.se1 = SENet(in_channel=shape[0] + 256)
        self.up_conv1 = Up(in_ch=shape[0]+256, out_ch=shape[0]//2+128) # 256*4*4*4

        self.se2 = SENet(in_channel=shape[0]//2+128+128)
        self.up_conv2 = Up(in_ch=shape[0]//2+128+128, out_ch=shape[0]//4+64+64) # 128*8*8*8

        self.se3 = SENet(in_channel=shape[0]//4+64+64+64)
        self.up_conv3 = Up(in_ch=shape[0]//4+64+64+64, out_ch=shape[0]//8+32+32+32) # 64*16*16*16

        self.se4 = SENet(in_channel=shape[0]//8+32+32+32+32)
        self.up_conv4 = Up(in_ch=shape[0]//8+32+32+32+32, out_ch=shape[0]//16+16+16+16+16) # 32*32*32*32

        self.se5 = SENet(in_channel=shape[0]//16+16+16+16+16+16)
        self.up_conv5 = Up(in_ch=shape[0]//16+16+16+16+16+16, out_ch=shape[0]//32+8+8+8+8+8) # 16*64*64*64

        self.conv = Conv3D(in_ch=shape[0]//32+8+8+8+8+8, out_ch=1) # 1*64*64*64

    def forward(self, x, features):
        """
        :param ten: re-parametrized latent variable
        :return: reconstructed image
        """
        x = self.fc(x)
        x = x.view(x.size(0), *self.shape)
        x = torch.cat((features[4], x), dim=1)
        x = self.se1(x)
        x = self.up_conv1(x)
        x = torch.cat((features[3], x), dim=1)
        x = self.se2(x)
        x = self.up_conv2(x)
        x = torch.cat((features[2], x), dim=1)
        x = self.se3(x)
        x = self.up_conv3(x)
        x = torch.cat((features[1], x), dim=1)
        x = self.se4(x)
        x = self.up_conv4(x)
        x = torch.cat((features[0], x), dim=1)
        x = self.se5(x)
        x = self.up_conv5(x)
        x = self.conv(x)

        return x
