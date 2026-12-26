"""Full CVT architecture adapted from the experiment implementation; see NOTICE.md."""

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearAttention(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

        self.q_linear = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear = nn.Linear(hidden_dim, hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def phi(self, x):
        return F.elu(x) + 1

    def forward(self, query, key, value):
        batch, seq_len, _ = query.shape

        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)

        Q = einops.rearrange(Q, "b s (h d) -> b h s d", h=self.n_heads)
        K = einops.rearrange(K, "b s (h d) -> b h s d", h=self.n_heads)
        V = einops.rearrange(V, "b s (h d) -> b h s d", h=self.n_heads)

        Q = self.phi(Q)
        K = self.phi(K)

        KV = torch.einsum("bhnd,bhne->bhde", K, V)
        K_sum = K.sum(dim=2)

        numerator = torch.einsum("bhnd,bhde->bhne", Q, KV)
        denom = torch.einsum("bhnd,bhd->bhn", Q, K_sum).unsqueeze(-1)

        output = numerator / (denom + 1e-6)
        output = self.dropout(output)

        output = einops.rearrange(output, "b h s d -> b s (h d)")
        return self.out_linear(output), None


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout=0.1):
        super().__init__()
        self.attn = LinearAttention(hidden_dim, n_heads, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class DepthwiseSeparableConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.depthwise = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
        )
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.depthwise(x)
        return self.pointwise(x)


class PositionEmbedding3D(nn.Module):
    def __init__(self, grid_dims, hidden_dim):
        super().__init__()
        self.n_d, self.n_h, self.n_w = grid_dims
        self.num_patches = self.n_d * self.n_h * self.n_w

        self.pos_embed_d = nn.Embedding(self.n_d, hidden_dim)
        self.pos_embed_h = nn.Embedding(self.n_h, hidden_dim)
        self.pos_embed_w = nn.Embedding(self.n_w, hidden_dim)

        d_indices = torch.arange(self.n_d)
        h_indices = torch.arange(self.n_h)
        w_indices = torch.arange(self.n_w)
        grid_d, grid_h, grid_w = torch.meshgrid(
            d_indices, h_indices, w_indices, indexing="ij"
        )
        self.register_buffer("grid_d", grid_d.flatten())
        self.register_buffer("grid_h", grid_h.flatten())
        self.register_buffer("grid_w", grid_w.flatten())

    def forward(self):
        pos_d_emb = self.pos_embed_d(self.grid_d)
        pos_h_emb = self.pos_embed_h(self.grid_h)
        pos_w_emb = self.pos_embed_w(self.grid_w)
        return (pos_d_emb + pos_h_emb + pos_w_emb).unsqueeze(0)


class PatchEmbedding(nn.Module):
    def __init__(
        self, in_channels, patch_size, hidden_dim, input_dims, use_ds_conv=True
    ):
        super().__init__()
        self.patch_size = patch_size
        self.use_ds_conv = use_ds_conv

        spatial_dims = [d // p for d, p in zip(input_dims, patch_size)]
        self.num_patches = spatial_dims[0] * spatial_dims[1] * spatial_dims[2]

        self.proj_conv = nn.Sequential(
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=patch_size,
                stride=patch_size,
                groups=in_channels,
            ),
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=hidden_dim,
                kernel_size=1,
                padding=0,
            ),
        )

        if use_ds_conv:
            self.ds_conv = DepthwiseSeparableConv3d(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1,
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.act = nn.GELU()

    def forward(self, x):
        x = self.proj_conv(x)

        if self.use_ds_conv:
            x = self.ds_conv(x)
            x = x.permute(0, 2, 3, 4, 1)
            x = self.act(self.norm(x))
            x = x.reshape(x.size(0), -1, x.size(-1))
        else:
            x = x.flatten(2).transpose(1, 2)

        return x


class BaseTransformer(nn.Module):
    def __init__(
        self,
        hidden_dim,
        n_heads,
        num_layers,
        grid_dims,
        use_cls_token=False,
        use_pos_embed=True,
        num_register_tokens=7,
    ):
        super().__init__()
        self.use_pos_embed = use_pos_embed
        self.num_register_tokens = num_register_tokens
        self.pos_embed = PositionEmbedding3D(grid_dims, hidden_dim)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, n_heads) for _ in range(num_layers)]
        )
        if use_cls_token and num_register_tokens > 0:
            self.cls_token = nn.Parameter(
                torch.zeros(1, num_register_tokens, hidden_dim)
            )

    def forward(self, x):
        if self.use_pos_embed:
            x = x + self.pos_embed()
        if hasattr(self, "cls_token"):
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        for block in self.transformer_blocks:
            x = block(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels,
        latent_dim,
        patch_size,
        hidden_dim,
        num_layers,
        n_heads,
        input_dims,
        use_ds_conv=True,
        use_pos_embed=True,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(
            in_channels, patch_size, hidden_dim, input_dims, use_ds_conv
        )

        grid_dims = [d // p for d, p in zip(input_dims, patch_size)]
        self.transformer = BaseTransformer(
            hidden_dim, n_heads, num_layers, grid_dims, use_pos_embed=use_pos_embed
        )

        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.transformer(x)
        x = x[:, 0, :]
        return self.mu(x), self.log_var(x)


class convblock3D(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.convblock = nn.Sequential(
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.convblock(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.act(self.norm(x))
        return x.permute(0, 4, 1, 2, 3)


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels,
        latent_dim,
        patch_size,
        hidden_dim,
        num_layers,
        n_heads,
        input_dims,
        use_pos_embed=True,
        decoder_register_tokens=7,
    ):
        super().__init__()
        self.decoder_register_tokens = decoder_register_tokens
        self.patch_size = patch_size
        self.input_dims = input_dims
        self.target = (180, 90, 90)

        grid_dims = [t // p for t, p in zip(self.target, patch_size)]
        self.n_d, self.n_h, self.n_w = grid_dims
        self.num_patches = self.n_d * self.n_h * self.n_w

        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.transformer = BaseTransformer(
            hidden_dim,
            n_heads,
            num_layers,
            grid_dims,
            use_cls_token=(decoder_register_tokens > 0),
            use_pos_embed=use_pos_embed,
            num_register_tokens=decoder_register_tokens,
        )

        self.convblock = convblock3D(hidden_dim)

        self.wh_expand = nn.ConvTranspose3d(
            hidden_dim, hidden_dim, kernel_size=4, stride=(1, 2, 2), padding=1, groups=2
        )
        self.upsample_blocks = nn.Sequential(
            nn.ConvTranspose3d(
                hidden_dim, hidden_dim, kernel_size=2, stride=(2, 1, 1), padding=1
            ),
            nn.Mish(),
            nn.ConvTranspose3d(hidden_dim, 3, kernel_size=5, stride=3, padding=2),
        )

        self.final_conv = nn.Sequential()
        self.pool = nn.AdaptiveAvgPool3d(self.target)

    def forward(self, z):
        b = z.size(0)

        z_proj = self.z_proj(z)
        z_proj_repeated = z_proj.unsqueeze(1).repeat(1, self.num_patches, 1)
        x = self.transformer(z_proj_repeated)

        if self.decoder_register_tokens > 0:
            x = x[:, self.decoder_register_tokens :, :]

        spatial_x = x.view(b, self.n_d, self.n_h, self.n_w, -1).permute(0, 4, 1, 2, 3)
        spatial_x = self.wh_expand(spatial_x)
        spatial_x = self.convblock(spatial_x)

        upsampled = self.upsample_blocks(spatial_x)
        output = self.final_conv(upsampled)

        return self.pool(output)


class VAE(nn.Module):
    def __init__(
        self,
        in_channels=3,
        latent_dim=10,
        patch_size=(5, 5, 5),
        hidden_dim=64,
        num_layers=1,
        n_heads=2,
        input_dims=(180, 90, 90),
        use_pos_embed=True,
        use_patch_ds_conv=True,
        decoder_register_tokens=7,
    ):
        super().__init__()
        self.encoder = Encoder(
            in_channels,
            latent_dim,
            (3, 18, 18),
            64,
            1,
            2,
            input_dims,
            use_ds_conv=use_patch_ds_conv,
            use_pos_embed=use_pos_embed,
        )
        self.decoder = Decoder(
            in_channels,
            latent_dim,
            patch_size,
            hidden_dim,
            num_layers,
            n_heads,
            input_dims,
            use_pos_embed=use_pos_embed,
            decoder_register_tokens=decoder_register_tokens,
        )

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        x = torch.log1p(1e-6 + x)
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decoder(z)
        recon = torch.expm1(recon) - 1e-6
        recon = F.relu(recon)
        return recon, mu, log_var
