import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.bn1 = nn.InstanceNorm2d(in_channels)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.bn2 = nn.InstanceNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class VITONGenerator(nn.Module):
    """VITON Generator Network"""
    def __init__(self, input_nc=29, output_nc=4, ngf=32):
        super(VITONGenerator, self).__init__()
        
        # Encoder with flexible input channels
        self.conv1 = nn.Conv2d(input_nc, ngf, 7, 1, 3)
        self.norm1 = nn.InstanceNorm2d(ngf)
        
        # Downsampling
        self.conv2 = nn.Conv2d(ngf, ngf * 2, 3, 2, 1)
        self.norm2 = nn.InstanceNorm2d(ngf * 2)
        
        self.conv3 = nn.Conv2d(ngf * 2, ngf * 4, 3, 2, 1)
        self.norm3 = nn.InstanceNorm2d(ngf * 4)
        
        # Residual blocks
        self.res_blocks = nn.Sequential(
            ResidualBlock(ngf * 4),
            ResidualBlock(ngf * 4),
            ResidualBlock(ngf * 4),
            ResidualBlock(ngf * 4)
        )
        
        # Upsampling
        self.upconv1 = nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, 2, 1, 1)
        self.norm4 = nn.InstanceNorm2d(ngf * 2)
        
        self.upconv2 = nn.ConvTranspose2d(ngf * 2, ngf, 3, 2, 1, 1)
        self.norm5 = nn.InstanceNorm2d(ngf)
        
        # Output layers
        self.conv_out = nn.Conv2d(ngf, output_nc, 7, 1, 3)
        
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        # Encoder
        x1 = self.relu(self.norm1(self.conv1(x)))
        x2 = self.relu(self.norm2(self.conv2(x1)))
        x3 = self.relu(self.norm3(self.conv3(x2)))
        
        # Residual blocks
        x4 = self.res_blocks(x3)
        
        # Decoder with skip connections
        x5 = self.relu(self.norm4(self.upconv1(x4)))
        x6 = self.relu(self.norm5(self.upconv2(x5)))
        
        # Output
        out = self.tanh(self.conv_out(x6))
        
        return out

class TryOnModule(nn.Module):
    """Complete VITON Try-On Module"""
    def __init__(self):
        super(TryOnModule, self).__init__()
        
        # Stage 1: Generate coarse result
        # Input: person_repr (25) + cloth (3) + cloth_mask (1) = 29 channels
        self.stage1 = VITONGenerator(input_nc=29, output_nc=4)
        
        # Stage 2: Refine result
        # Input: person_repr (25) + warped_cloth (3) + warped_mask (1) = 29 channels
        self.stage2 = VITONGenerator(input_nc=29, output_nc=3)
        
    def forward(self, person_representation, cloth, cloth_mask):
        # Ensure inputs have batch dimension and correct shape
        if person_representation.dim() == 3:
            person_representation = person_representation.unsqueeze(0)
        if cloth.dim() == 3:
            cloth = cloth.unsqueeze(0)
        if cloth_mask.dim() == 3:
            cloth_mask = cloth_mask.unsqueeze(0)
        
        # Ensure all tensors have same spatial dimensions
        h, w = person_representation.shape[2:]
        cloth = F.interpolate(cloth, size=(h, w), mode='bilinear', align_corners=False)
        cloth_mask = F.interpolate(cloth_mask, size=(h, w), mode='bilinear', align_corners=False)
        
        # Stage 1: Generate coarse result and warped cloth
        stage1_input = torch.cat([person_representation, cloth, cloth_mask], dim=1)
        stage1_output = self.stage1(stage1_input)
        
        # Split stage1 output
        warped_cloth = stage1_output[:, :3, :, :]
        warped_mask = stage1_output[:, 3:4, :, :]
        
        # Stage 2: Generate final result
        stage2_input = torch.cat([person_representation, warped_cloth, warped_mask], dim=1)
        final_result = self.stage2(stage2_input)
        
        return final_result, warped_cloth, warped_mask