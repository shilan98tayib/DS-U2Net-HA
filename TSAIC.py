import torch
import torch.nn as nn


class TemporalSpectralCrossAttentionSegment(nn.Module):
    """
    Temporal-Spectral Attention Segment.

    Input shape:
        x: (B, C, T, F)

    Output shape:
        out: (B, C, T, F)
    """

    def __init__(self, in_channels: int, hidden_dim: int, num_heads: int = 4):
        super().__init__()

        if in_channels % num_heads != 0:
            raise ValueError(
                f"in_channels ({in_channels}) must be divisible by num_heads ({num_heads})."
            )

        # Temporal branch: attention over time for each frequency bin
        self.tmha = nn.MultiheadAttention(
            embed_dim=in_channels,
            num_heads=num_heads,
            batch_first=True
        )
        self.t_ln1 = nn.LayerNorm(in_channels)
        self.t_ln2 = nn.LayerNorm(in_channels)
        self.t_ln3 = nn.LayerNorm(in_channels)

        self.t_cffn = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1)
        )

        # Spectral branch: attention over frequency for each time frame
        self.smha = nn.MultiheadAttention(
            embed_dim=in_channels,
            num_heads=num_heads,
            batch_first=True
        )
        self.s_ln1 = nn.LayerNorm(in_channels)
        self.s_ln2 = nn.LayerNorm(in_channels)
        self.s_ln3 = nn.LayerNorm(in_channels)

        self.s_cffn = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1)
        )

    def forward(self, x):
        B, C, T, F = x.shape

        # Temporal Attention Transformer (TAT)
        xt = x.permute(0, 3, 2, 1).reshape(B * F, T, C)
        xt_norm = self.t_ln1(xt)
        tmha_out, _ = self.tmha(xt_norm, xt_norm, xt_norm)
        xt_norm = self.t_ln2(tmha_out)
        xt4 = xt_norm.reshape(B, F, T, C).permute(0, 3, 2, 1)
        t_ffn = self.t_cffn(xt4)
        xt_norm = t_ffn.permute(0, 2, 3, 1)
        xt5 = self.t_ln3(xt_norm)
        xt_norm = xt5.permute(0, 3, 1, 2).contiguous()
        x_tat = x + xt_norm


        # Spectral Attention Transformer (SAT)
        xs = x_tat.permute(0, 2, 3, 1).reshape(B * T, F, C)
        xs_norm = self.s_ln1(xs)
        smha_out, _ = self.smha(xs_norm, xs_norm, xs_norm)
        xs_norm = self.s_ln2(smha_out)
        xs4 = xs_norm.reshape(B, T, F, C).permute(0, 3, 1, 2)
        s_ffn = self.s_cffn(xs4)
        xs_norm = s_ffn.permute(0, 2, 3, 1)
        xs5 = self.s_ln3(xs_norm)
        xs_norm = xs5.permute(0, 3, 1, 2).contiguous()
        out = x_tat + xs_norm

        return out


class ChannelAttentionSegment(nn.Module):
    """
    Channel Attention Segment.

    Input shape:
        x: (B, C, T, F)

    Output shape:
        out: (B, C, T, F)
    """

    def __init__(self, in_channels: int, shuffle_groups: int = 2):
        super().__init__()
        if shuffle_groups < 1:
            raise ValueError("shuffle_groups must be >= 1")

        if in_channels % shuffle_groups != 0:
            raise ValueError(
                "in_channels must be divisible by shuffle_groups"
            )

        self.shuffle_groups = shuffle_groups

        # Sequential 2D convolutions
        self.conv1 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(3, 1),
            padding=(1, 0)
        )

        self.conv2 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(1, 3),
            padding=(0, 1)
        )

        # Channel attention
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        self.attention = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

        # Output projection

        self.conv_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def channel_shuffle(self, x):
        B, C, T, F = x.shape
        groups = self.shuffle_groups

        x = x.reshape(
            B, groups, C // groups, T, F
        )

        x = x.transpose(1, 2).contiguous()

        x = x.reshape(B, C, T, F)

        return x

    def forward(self, x):
        # 1. Sequential convolutions
        out = self.conv1(x)
        out = self.conv2(out)

        # 2. Global average pooling
        gap = self.global_avg_pool(out)

        # (B, C, 1, 1) -> (B, 1, C)
        gap = gap.squeeze(-1).transpose(1, 2)

        # 3. Channel attention: Conv1D(3)
        ca = self.attention(gap)

        # (B, 1, C) -> (B, C, 1, 1)
        ca = ca.transpose(1, 2).unsqueeze(-1)


        ca = self.sigmoid(ca)


        # 4. Channel recalibration
        out = out * ca

        # 5. Pointwise convolution
        out = self.conv_out(out)

        # 6. Residual connection
        out = out + x

        # 7. Channel shuffling
        out = self.channel_shuffle(out)

        return out






class TSAIC(nn.Module):
    """
    Temporal-Spectral Attention with Integrated Channel attention (TSAIC).

    The module combines:
        1. Temporal-Spectral Cross-Attention branch.
        2. Channel Attention branch.

    Input shape:
        x: (B, C, T, F)

    Output shape:
        out: (B, C, T, F)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        num_heads: int = 4,
        alpha: float = 1.0,
        beta: float = 1.0
    ):
        super().__init__()

        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(beta, dtype=torch.float32))

        self.temporal_spectral = TemporalSpectralCrossAttentionSegment(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_heads=num_heads
        )

        self.channel_attention = ChannelAttentionSegment(
            in_channels=in_channels
        )

    def forward(self, x):
        temporal_spectral_features = self.temporal_spectral(x)
        channel_features = self.channel_attention(x)

        out = self.alpha * temporal_spectral_features + self.beta * channel_features

        return out
