__version__ = "1.0.0"

# preserved here for legacy reasons
__model_version__ = "latest"

import audiotools

audiotools.ml.BaseModel.INTERN += ["wnac.**", "aar.**", "downstream.LatentMaskedTP"]
audiotools.ml.BaseModel.EXTERN += ["einops", "librosa", "transformers", "sys"]

from . import nn
from . import model
from . import utils
from .model import WNAC
from .model import WNACFile
from .model import AAR

from ._compat import register_legacy_imports

register_legacy_imports()
