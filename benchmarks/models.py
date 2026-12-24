"""Model registry for the pteval empirical benchmark suite.

The registry contains ten standard vision and Transformer models. Exact
torchvision or timm architectures are used when those optional packages are
installed. Pure-PyTorch fallbacks keep the suite runnable without downloads.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

VOCAB_SIZE = 1024

ModelBuild = Tuple[nn.Module, str]
ModelFactory = Callable[[], ModelBuild]
InputShapeFn = Callable[[int], Tuple[int, ...]]
ModelSpec = Tuple[ModelFactory, InputShapeFn, str, bool]


class _ConvBlock(nn.Module):
    """Small convolution block used by fallback models."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _FallbackCNN(nn.Module):
    """Compact ResNet-like CNN used when torchvision is unavailable."""

    def __init__(
        self,
        widths: Tuple[int, ...] = (32, 64, 128, 256),
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        layers = []
        in_channels = 3
        for width in widths:
            layers.append(_ConvBlock(in_channels, width))
            in_channels = width
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def _make_transformer_encoder(
    layer: TransformerEncoderLayer, num_layers: int
) -> TransformerEncoder:
    """Build a TransformerEncoder without the fused nested-tensor fast path."""
    try:
        return TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
    except TypeError:
        return TransformerEncoder(layer, num_layers=num_layers)


class _FallbackViT(nn.Module):
    """Compact ViT used when torchvision and timm are unavailable."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        dim: int = 192,
        depth: int = 4,
        heads: int = 6,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        grid = image_size // patch_size
        self.patch_embed = nn.Conv2d(
            3, dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid + 1, dim))
        layer = TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = _make_transformer_encoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.norm(self.encoder(x))
        return self.head(x[:, 0])


class _EncoderClassifier(nn.Module):
    """Six-layer Transformer encoder classifier built with torch.nn."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        num_layers: int = 6,
        max_seq_len: int = 128,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = _make_transformer_encoder(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        positions = (
            torch.arange(seq_len, device=input_ids.device)
            .unsqueeze(0)
            .expand(batch, seq_len)
        )
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.norm(self.encoder(x))
        return self.head(x.mean(dim=1))


class _CausalTransformerLM(nn.Module):
    """GPT-2-style causal Transformer language model built with torch.nn."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        num_layers: int = 6,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = _make_transformer_encoder(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        positions = (
            torch.arange(seq_len, device=input_ids.device)
            .unsqueeze(0)
            .expand(batch, seq_len)
        )
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.full(
                (seq_len, seq_len),
                float("-inf"),
                device=input_ids.device,
                dtype=x.dtype,
            ),
            diagonal=1,
        )
        x = self.norm(self.encoder(x, mask=causal_mask))
        return self.head(x)


class _SmokeCNN(nn.Module):
    """Tiny CNN for smoke runs."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _SmokeTransformer(nn.Module):
    """Tiny Transformer classifier for smoke runs."""

    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB_SIZE, 32)
        layer = TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = _make_transformer_encoder(layer, 1)
        self.head = nn.Linear(32, 16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.encoder(self.token_embedding(input_ids))
        return self.head(x.mean(dim=1))


def _call_torchvision_builder(builder: Callable[..., nn.Module]) -> nn.Module:
    """Call a torchvision builder across old and new torchvision APIs."""
    try:
        return builder(weights=None)
    except TypeError:
        return builder(pretrained=False)


def _torchvision_model(name: str, fallback: ModelFactory) -> ModelBuild:
    """Build a torchvision model without weights, or use a torch fallback."""
    if find_spec("torchvision") is not None:
        try:
            import torchvision.models as tvm

            builder = getattr(tvm, name)
            return _call_torchvision_builder(builder), "torchvision"
        except Exception:
            pass
    return fallback(), "fallback"


def _timm_or_torchvision_model(
    torchvision_name: str,
    timm_name: str,
    fallback: ModelFactory,
) -> ModelBuild:
    """Build a vision Transformer from torchvision, timm, or a fallback."""
    if find_spec("torchvision") is not None:
        try:
            import torchvision.models as tvm

            builder = getattr(tvm, torchvision_name)
            return _call_torchvision_builder(builder), "torchvision"
        except Exception:
            pass
    if find_spec("timm") is not None:
        try:
            import timm

            return timm.create_model(timm_name, pretrained=False), "timm"
        except Exception:
            pass
    return fallback(), "fallback"


def _image_shape(batch_size: int) -> Tuple[int, ...]:
    return (batch_size, 3, 224, 224)


def _sequence_shape(batch_size: int) -> Tuple[int, ...]:
    return (batch_size, 128)


def _smoke_image_shape(batch_size: int) -> Tuple[int, ...]:
    return (batch_size, 3, 32, 32)


def _smoke_sequence_shape(batch_size: int) -> Tuple[int, ...]:
    return (batch_size, 16)


def _fallback_resnet18() -> nn.Module:
    return _FallbackCNN(widths=(32, 64, 128, 256))


def _fallback_resnet50() -> nn.Module:
    return _FallbackCNN(widths=(32, 64, 128, 256, 512))


def _fallback_mobilenet_small() -> nn.Module:
    return _FallbackCNN(widths=(16, 32, 64, 128))


def _fallback_mobilenet_large() -> nn.Module:
    return _FallbackCNN(widths=(32, 64, 128, 256))


def _fallback_convnext() -> nn.Module:
    return _FallbackCNN(widths=(48, 96, 192, 384))


def _fallback_efficientnet() -> nn.Module:
    return _FallbackCNN(widths=(24, 40, 80, 160))


def _fallback_vit() -> nn.Module:
    return _FallbackViT(dim=256, depth=4, heads=8)


def _fallback_swin() -> nn.Module:
    return _FallbackViT(dim=256, depth=2, heads=8)


def get_model_registry(smoke: bool = False) -> Dict[str, ModelSpec]:
    """Return the benchmark model registry.

    Each value is ``(model_fn, input_shape_fn, family, dtype_supported)``.
    ``model_fn`` returns ``(model, source)``, where ``source`` is one of
    ``"torchvision"``, ``"timm"``, ``"torch_nn"``, or ``"fallback"``. A
    fallback source means the model is not the named architecture. The model
    uses random weights and needs no downloads. ``input_shape_fn`` maps a
    batch size to a tensor shape. ``family`` is one of ``"cnn"``,
    ``"vision_transformer"``, or ``"sequence_transformer"``.
    ``dtype_supported`` is a boolean that marks whether FP16 and BF16 runs are
    supported when the device allows them.

    Args:
        smoke: If ``True``, return two tiny CPU-friendly models.

    Returns:
        Dictionary from model name to model specification tuple.
    """
    if smoke:
        return {
            "smoke_cnn": (
                lambda: (_SmokeCNN(), "torch_nn"),
                _smoke_image_shape,
                "cnn",
                True,
            ),
            "smoke_transformer": (
                lambda: (_SmokeTransformer(), "torch_nn"),
                _smoke_sequence_shape,
                "sequence_transformer",
                True,
            ),
        }

    specs: Dict[str, ModelSpec] = {
        "resnet18": (
            lambda: _torchvision_model("resnet18", _fallback_resnet18),
            _image_shape,
            "cnn",
            True,
        ),
        "resnet50": (
            lambda: _torchvision_model("resnet50", _fallback_resnet50),
            _image_shape,
            "cnn",
            True,
        ),
        "mobilenet_v3_small": (
            lambda: _torchvision_model(
                "mobilenet_v3_small", _fallback_mobilenet_small
            ),
            _image_shape,
            "cnn",
            True,
        ),
        "mobilenet_v3_large": (
            lambda: _torchvision_model(
                "mobilenet_v3_large", _fallback_mobilenet_large
            ),
            _image_shape,
            "cnn",
            True,
        ),
        "convnext_tiny": (
            lambda: _torchvision_model("convnext_tiny", _fallback_convnext),
            _image_shape,
            "cnn",
            True,
        ),
        "efficientnet_b0": (
            lambda: _torchvision_model(
                "efficientnet_b0", _fallback_efficientnet
            ),
            _image_shape,
            "cnn",
            True,
        ),
        "vit_b_16": (
            lambda: _timm_or_torchvision_model(
                "vit_b_16", "vit_base_patch16_224", _fallback_vit
            ),
            _image_shape,
            "vision_transformer",
            True,
        ),
        "swin_t": (
            lambda: _timm_or_torchvision_model(
                "swin_t", "swin_tiny_patch4_window7_224", _fallback_swin
            ),
            _image_shape,
            "vision_transformer",
            True,
        ),
        "transformer_encoder_6l": (
            lambda: (_EncoderClassifier(), "torch_nn"),
            _sequence_shape,
            "sequence_transformer",
            True,
        ),
        "gpt2_style_causal": (
            lambda: (_CausalTransformerLM(), "torch_nn"),
            _sequence_shape,
            "sequence_transformer",
            True,
        ),
    }
    return specs
