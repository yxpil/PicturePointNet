"""PicturePointNet

核心命题：神经网络无非描述关系。把每一层抽象成一张 RGBA 图片——
像素是神经元，RGB 是特征，明度是权重幅值，Alpha 是连接门控，
像素邻接是连接拓扑。用统计学与经典图像算子替代可微分层，
从而在 CPU / NPU / 老显卡上运行，完全不依赖 CUDA。
"""

from .codec import ByteGridCodec, NgramStatsCodec, HybridCodec
from .texture import TextureLayer
from .operators import (
    conv2d, correlate, gaussian_pyramid, morphology,
    histogram_backproject, relation_graph,
)
from .backends import get_backend, list_backends

__version__ = "0.10.0"
def __getattr__(name):
    """惰性导出：避免 math_ops/router 在包导入时就被拉进来
    （否则 `python -m ppn.math_ops` 会触发 runpy 的重复导入警告）。"""
    if name == "PictureArithmetic":
        from .math_ops import PictureArithmetic
        return PictureArithmetic
    if name == "Router":
        from .router import Router
        return Router
    if name == "PenaltyTexture":
        from .penalty import PenaltyTexture
        return PenaltyTexture
    if name in ("PixelNet", "PixelColorRetriever", "ColorRelation"):
        from . import pixel_net
        return getattr(pixel_net, name)
    if name in ("LayeredPixelNet", "LayerAnatomy"):
        from . import layered_net
        return getattr(layered_net, name)
    if name in ("PictureLayer", "PixelFeedForward", "SharedFeedForward",
                "ColorRelationLayer", "AvgPool2d", "MaxPool2d", "PictureStack",
                "make_layer"):
        from . import picture_layers
        return getattr(picture_layers, name)
    if name in ("PatchConv2d", "LocalPatch2d"):
        from . import conv_net
        return getattr(conv_net, name)
    if name in ("MultiPatchConv2d", "ConvPictureNet"):
        from . import conv_cnn
        return getattr(conv_cnn, name)
    if name in ("SparseAttentionPicture", "AttentionPictureNet", "attention_mask_matrix",
                "neighbour_table", "mask_density", "layer_head_attention",
                "attention_row_to_pixels"):
        from . import sparse_attention
        return getattr(sparse_attention, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ByteGridCodec", "NgramStatsCodec", "HybridCodec", "TextureLayer",
    "conv2d", "correlate", "gaussian_pyramid", "morphology",
    "histogram_backproject", "relation_graph",
    "get_backend", "list_backends", "PictureArithmetic", "Router", "PenaltyTexture",
    "PixelNet", "PixelColorRetriever", "ColorRelation",
    "LayeredPixelNet", "LayerAnatomy",
    "PictureLayer", "PixelFeedForward", "SharedFeedForward", "ColorRelationLayer",
    "AvgPool2d", "MaxPool2d", "PictureStack", "make_layer",
    "PatchConv2d", "LocalPatch2d", "MultiPatchConv2d", "ConvPictureNet",
    "SparseAttentionPicture", "AttentionPictureNet", "attention_mask_matrix",
    "neighbour_table", "mask_density", "layer_head_attention", "attention_row_to_pixels",
]
