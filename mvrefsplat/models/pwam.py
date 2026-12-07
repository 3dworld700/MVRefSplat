"""Pixel-word alignment layers adapted from the upstream referring model."""
import torch
from torch import nn
import torch.nn.functional as F


class SpatialImageLanguageAttention(nn.Module):
    """ Spatial Image-Language Attention Module """
    def __init__(self, v_in_channels, l_in_channels, key_channels, value_channels, out_channels=None, num_heads=1):
        super(SpatialImageLanguageAttention, self).__init__()
        # x (visual): (B, H*W, v_in_channels)
        # l (language): (B, l_in_channels, N_l)
        # l_mask: (B, N_l, 1)
        self.v_in_channels = v_in_channels
        self.l_in_channels = l_in_channels
        self.out_channels = out_channels
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.num_heads = num_heads
        if out_channels is None:
            self.out_channels = self.value_channels

        # Key: generated from language features
        self.f_key = nn.Sequential(
            nn.Conv1d(self.l_in_channels, self.key_channels, kernel_size=1, stride=1),
        )

        # Query: generated from visual features
        self.f_query = nn.Sequential(
            nn.Conv1d(self.v_in_channels, self.key_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.key_channels),
        )

        # Value: generated from language features
        self.f_value = nn.Sequential(
            nn.Conv1d(self.l_in_channels, self.value_channels, kernel_size=1, stride=1),
        )

        # Output projection layer
        self.W = nn.Sequential(
            nn.Conv1d(self.value_channels, self.out_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.out_channels),
        )

    def forward(self, x, l, l_mask):
        # x (visual): (B, H*W, v_in_channels)
        # l (language): (B, N_l, l_in_channels)
        # l_mask: (B, N_l)
        B, HW = x.size(0), x.size(1)
        x = x.permute(0, 2, 1)  # (B, v_in_channels, H*W)
        l = l.permute(0, 2, 1)  # (B, l_in_channels, N_l)
        l_mask = l_mask.permute(0, 2, 1)  # (B, 1, N_l)

        # 1. Generate Query, Key, Value
        query = self.f_query(x)  # (B, key_channels, H*W)
        query = query.permute(0, 2, 1)  # (B, H*W, key_channels)
        key = self.f_key(l)  # (B, key_channels, N_l)
        value = self.f_value(l)  # (B, value_channels, N_l)

        # 2. Apply language mask to ignore padding words
        key = key * l_mask
        value = value * l_mask
        n_l = value.size(-1)

        # 3. Reshape for multi-head attention
        query = query.reshape(B, HW, self.num_heads, self.key_channels//self.num_heads).permute(0, 2, 1, 3)
        key = key.reshape(B, self.num_heads, self.key_channels//self.num_heads, n_l)
        value = value.reshape(B, self.num_heads, self.value_channels//self.num_heads, n_l)
        l_mask = l_mask.unsqueeze(1)  # (B, 1, 1, N_l)

        # 4. Compute attention scores
        sim_map = torch.matmul(query, key)  # (B, num_heads, H*W, N_l)
        sim_map = (self.key_channels ** -.5) * sim_map

        # 5. Apply language mask
        sim_map = sim_map + (1e4*l_mask - 1e4)
        sim_map = F.softmax(sim_map, dim=-1)  # (B, num_heads, H*W, N_l)

        # 6. Compute weighted sum of values based on attention scores
        out = torch.matmul(sim_map, value.permute(0, 1, 3, 2))  # (B, num_heads, H*W, value_channels//num_heads)
        out = out.permute(0, 2, 1, 3).contiguous().reshape(B, HW, self.value_channels)  # (B, H*W, value_channels)

        # 7. Final output projection
        out = out.permute(0, 2, 1)  # (B, value_channels, HW)
        out = self.W(out)
        out = out.permute(0, 2, 1)  # (B, HW, value_channels)

        return out


class PWAM(nn.Module):
    """ Pixel-Word Alignment Module """
    def __init__(self, dim, v_in_channels, l_in_channels, key_channels, value_channels, num_heads=0, dropout=0.0):
        super(PWAM, self).__init__()
        # Projection layer for visual features
        self.vis_project = nn.Sequential(nn.Conv1d(dim, dim, 1, 1),
                                         nn.GELU(),
                                         nn.Dropout(dropout)
                                        )

        # Core spatial image-language attention module
        self.image_lang_att = SpatialImageLanguageAttention(v_in_channels,
                                                            l_in_channels,
                                                            key_channels,
                                                            value_channels,
                                                            out_channels=value_channels,
                                                            num_heads=num_heads)

        # Projection layer for fused multimodal features
        self.project_mm = nn.Sequential(nn.Conv1d(value_channels, value_channels, 1, 1),
                                        nn.GELU(),
                                        nn.Dropout(dropout)
                                        )

    def forward(self, x, l, l_mask):
        vis = self.vis_project(x.permute(0, 2, 1))  # (B, dim, H*W)

        lang = self.image_lang_att(x, l, l_mask)  # (B, H*W, dim)
        lang = lang.permute(0, 2, 1)  # (B, dim, H*W)

        mm = torch.mul(vis, lang)
        mm = self.project_mm(mm)
        mm = mm.permute(0, 2, 1)
        return mm
