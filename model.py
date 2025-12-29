import torch.nn as nn
import torch


class EmbeddingLayer(nn.Module):
    def __init__(self, n_channels, image_size, embed_dim, patch_size, dropout):
        super().__init__()
        self.pat_embedding = nn.Conv2d(
            n_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, (image_size // patch_size) ** 2 + 1, embed_dim)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.pat_embedding(x).flatten(2).transpose(1, 2)
        B, N, E = x.shape
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embedding
        x = self.dropout(x)
        return x


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, n_attention_heads):
        super().__init__()
        self.queries = nn.Linear(embed_dim, embed_dim)
        self.keys = nn.Linear(embed_dim, embed_dim)
        self.values = nn.Linear(embed_dim, embed_dim)
        self.out_projection = nn.Linear(embed_dim, embed_dim)

        self.n_attention_heads = n_attention_heads
        self.head_embed_dim = embed_dim // n_attention_heads
        self.scale = self.head_embed_dim**-0.5

    def forward(self, x):
        B, N, E = x.shape
        q = (
            self.queries(x)
            .reshape(B, N, self.n_attention_heads, self.head_embed_dim)
            .transpose(1, 2)
        )
        k = (
            self.keys(x)
            .reshape(B, N, self.n_attention_heads, self.head_embed_dim)
            .transpose(1, 2)
        )
        v = (
            self.values(x)
            .reshape(B, N, self.n_attention_heads, self.head_embed_dim)
            .transpose(1, 2)
        )

        atten = q @ k.transpose(2, 3) * self.scale
        atten = atten.softmax(dim=-1)

        x = atten @ v
        x = x.transpose(1, 2).reshape(B, N, E)
        x = self.out_projection(x)
        return x


class Encoder(nn.Module):
    def __init__(self, embed_dim, n_attention_heads, dropout, forward_mul):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention(embed_dim, n_attention_heads)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, embed_dim * forward_mul)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(embed_dim * forward_mul, embed_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout1(self.attention(self.norm1(x)))
        x = x + self.dropout2(self.fc2(self.activation(self.fc1(self.norm2(x)))))
        return x


class Classifier(nn.Module):
    def __init__(self, embed_dim, n_classes):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(embed_dim, n_classes)

    def forward(self, x):
        x = x[:, 0, :]
        x = self.fc2(self.activation(self.fc1(x)))
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        n_channels,
        image_size,
        embed_dim,
        patch_size,
        n_attention_heads,
        dropout,
        forward_mul,
        n_layers,
        n_classes,
    ):
        super().__init__()

        self.embedding_layer = EmbeddingLayer(
            n_channels, image_size, embed_dim, patch_size, dropout
        )
        self.encoder = nn.ModuleList(
            [
                Encoder(embed_dim, n_attention_heads, dropout, forward_mul)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = Classifier(embed_dim, n_classes)
        self.apply(self._init_weights)

    def forward(self, x):
        x = self.embedding_layer(x)
        for block in self.encoder:
            x = block(x)
        x = self.norm(x)
        x = self.classifier(x)
        return x


    def _init_weights(self, model):
        if isinstance(model, nn.Linear) or isinstance(model, nn.Conv2d):
            nn.init.trunc_normal_(model.weight, mean=0, std=0.02)
            if model.bias is not None:
                nn.init.constant_(model.bias, 0)
        elif isinstance(model, nn.LayerNorm):
            nn.init.trunc_normal_(model.weight, 1)
            nn.init.constant_(model.bias, 0)
        elif isinstance(model, EmbeddingLayer):
            nn.init.trunc_normal_(model.pos_embedding, mean=0, std=0.02)
            nn.init.trunc_normal_(model.cls_token, mean=0, std=0.02)
