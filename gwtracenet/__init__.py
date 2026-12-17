"""GWTraceNet: Improving DINOv2 for Automatic Great Wall Trace Segmentation."""

from .models import GWTraceNet
from .losses import GWTraceNetLoss

__all__ = ["GWTraceNet", "GWTraceNetLoss"]
