# ~/ancproject/models/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

#######################################################################
# TinyUNetSpec - Improved
# -----------------------
# A lightweight 2D U-Net operating on STFT magnitude spectrograms.
# Optimized for embedded deployment (e.g., STM32H7).
# 
# Key Features:
#   - Skip connections (Encoder -> Decoder) to preserve phase/detail.
#   - 3 Encoder layers + 3 Decoder layers.
#   - Batch Normalization for training stability.
#   - Residual blocks to prevent gradient vanishing.
#   - Self-Attention mechanism in the bottleneck for global context.
#   - Depthwise Separable Convolutions to reduce parameter count (~71K params).
#
# Input : [B, 1, F, T]  (Magnitude Spectrogram)
# Output: [B, 1, F, T]  (Mask values in [0, 1] range)
#######################################################################


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution:
    Splits convolution into depthwise (channel-independent) and pointwise (1x1) steps.
    Significantly reduces parameters and FLOPs with minimal performance loss.
    """
    
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size, padding=kernel_size // 2, groups=in_ch
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1)
    
    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ResidualBlock(nn.Module):
    """
    Standard Residual Block:
    y = F(x) + x
    Helps in training deeper networks by allowing gradient flow through the shortcut.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class SelfAttention2D(nn.Module):
    """
    Lightweight Self-Attention Module:
    Captures global dependencies in the feature map (bottleneck).
    Useful for distinguishing periodic noise patterns across the entire time-frequency frame.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        # Reduce dimension for query/key to save computation
        self.query = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Flatten spatial dimensions (H, W) -> N
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)  # [B, HW, C//8]
        k = self.key(x).view(B, -1, H * W)                      # [B, C//8, HW]
        v = self.value(x).view(B, -1, H * W)                    # [B, C, HW]
        
        # Compute attention map
        attn = F.softmax(torch.bmm(q, k), dim=-1)              # [B, HW, HW]
        
        # Apply attention to values
        out = torch.bmm(v, attn.permute(0, 2, 1))              # [B, C, HW]
        out = out.view(B, C, H, W)
        
        # Residual connection with learnable scale (gamma)
        return self.gamma * out + x


class EncoderBlock(nn.Module):
    """
    Encoder Block:
    1. Depthwise Sep Conv -> BN -> ReLU
    2. Residual Block
    3. Max Pooling (2x2)
    Returns: (processed_feature, pooled_feature)
    """
    
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DepthwiseSeparableConv(in_ch, out_ch)
        self.bn = nn.BatchNorm2d(out_ch)
        self.res = ResidualBlock(out_ch)
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.res(x)
        pooled = self.pool(x)
        return x, pooled  # Return x for skip connection


class DecoderBlock(nn.Module):
    """
    Decoder Block:
    1. Upsample (Transposed Conv)
    2. Concatenate with Skip Connection
    3. Depthwise Sep Conv -> BN -> ReLU
    4. Residual Block
    """
    
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
        self.conv = DepthwiseSeparableConv(in_ch + skip_ch, out_ch)
        self.bn = nn.BatchNorm2d(out_ch)
        self.res = ResidualBlock(out_ch)
    
    def forward(self, x, skip):
        x = self.up(x)
        
        # Handle size mismatch (padding/cropping) due to odd dimensions
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        
        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn(self.conv(x)))
        x = self.res(x)
        return x


class TinyUNetSpec(nn.Module):
    """
    TinyUNetSpec Architecture:
    A specialized U-Net for efficient speech enhancement on edge devices.
    """

    def __init__(self, in_ch: int = 1, base: int = 16):
        super().__init__()
        
        # Encoder Pathway
        self.enc1 = EncoderBlock(in_ch, base)       # 1 -> base
        self.enc2 = EncoderBlock(base, base * 2)    # base -> 2*base
        self.enc3 = EncoderBlock(base * 2, base * 4) # 2*base -> 4*base
        
        # Bottleneck (Deepest point)
        self.bottleneck = nn.Sequential(
            DepthwiseSeparableConv(base * 4, base * 4),
            nn.BatchNorm2d(base * 4),
            nn.ReLU(inplace=True),
            SelfAttention2D(base * 4),
            ResidualBlock(base * 4),
        )
        
        # Decoder Pathway
        self.dec3 = DecoderBlock(base * 4, base * 4, base * 2)  # skip from enc3
        self.dec2 = DecoderBlock(base * 2, base * 2, base)       # skip from enc2
        self.dec1 = DecoderBlock(base, base, base)               # skip from enc1
        
        # Final Output Layer
        self.out_conv = nn.Sequential(
            nn.Conv2d(base, 1, kernel_size=1),
            nn.Sigmoid(),  # Sigmoid ensures mask is in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward Pass
        x: [B, 1, F, T] (STFT magnitude)
        Returns: [B, 1, F, T] (Predicted Mask)
        """
        # Encoder (save skips)
        skip1, e1 = self.enc1(x)    # skip1: [B, base, F, T]
        skip2, e2 = self.enc2(e1)   # skip2: [B, 2*base, F/2, T/2]
        skip3, e3 = self.enc3(e2)   # skip3: [B, 4*base, F/4, T/4]
        
        # Bottleneck
        b = self.bottleneck(e3)     # [B, 4*base, F/8, T/8]
        
        # Decoder (use skips)
        d3 = self.dec3(b, skip3)    # [B, 2*base, F/4, T/4]
        d2 = self.dec2(d3, skip2)   # [B, base, F/2, T/2]
        d1 = self.dec1(d2, skip1)   # [B, base, F, T]
        
        # Output mask
        out = self.out_conv(d1)
        
        # Ensure output matches input size exactly
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        return out


