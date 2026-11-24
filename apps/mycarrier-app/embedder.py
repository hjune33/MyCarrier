"""Bridge to the shared, hash-pinned Last2 runtime; no weight downloads."""
import os
from pathlib import Path
import sys
import threading

RESEARCH_ROOT=Path(os.environ.get('MYCARRIER_RESEARCH_ROOT',Path(__file__).resolve().parents[2])).expanduser().resolve()
if not (RESEARCH_ROOT/'services/carrier_service/model.py').is_file():
    raise RuntimeError('Set MYCARRIER_RESEARCH_ROOT to the verified research checkout containing services/carrier_service')
sys.path.insert(0,str(RESEARCH_ROOT/'services'))
from carrier_service.images import (DEFAULT_LIMITS, ImageValidationError, decode_image,
                                     validate_registration_pair)
from carrier_service.model import (FixedLast2Embedder, ModelBusyError, ModelError,
                                    ModelResourceError, ModelUnavailableError,
                                    prototype_from_embeddings)
from carrier_service.protection import ProtectedImagePolicy
from carrier_service.decision import DevelopmentPolicy

_model=None
_load_lock=threading.Lock()


def get_embedder():
    global _model
    with _load_lock:
        if _model is None:_model=FixedLast2Embedder(RESEARCH_ROOT)
    return _model


def embed(img_bgr):
    """Legacy BGR adapter; new HTTP registration uses exactly two decoded photos."""
    import numpy as np
    from PIL import Image
    values=np.asarray(img_bgr)
    if values.ndim!=3 or values.shape[2]!=3 or values.dtype!=np.uint8:
        raise ValueError('Expected uint8 BGR image')
    image=Image.fromarray(values[:,:,::-1].copy(),'RGB')
    try:return get_embedder().embed(image).vector
    finally:image.close()
