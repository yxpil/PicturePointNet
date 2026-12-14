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

__version__ = "0.1.0"
__all__ = [
    "ByteGridCodec", "NgramStatsCodec", "HybridCodec", "TextureLayer",
    "conv2d", "correlate", "gaussian_pyramid", "morphology",
    "histogram_backproject", "relation_graph",
    "get_backend", "list_backends",
]
