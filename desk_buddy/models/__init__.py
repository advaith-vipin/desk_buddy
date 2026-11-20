"""Central, on-demand AI model lifecycle management.

Every heavy model in Desk Buddy (DEIMv2 object detection, Grounding DINO
open-vocabulary detection, InsightFace face recognition, the local
conversation LLM) is owned by :class:`ModelManager`.
Features acquire a *lease* for as long as they need a model; when the last
lease is released the model is unloaded and its memory is released.

Nothing in this package imports torch/transformers at module import time.  The
loaders are lazy callables, so starting Desk Buddy never pays the cost (or the
RAM) of a model that is not being used yet.
"""

from desk_buddy.models.manager import (
    MODEL_DEIMV2,
    MODEL_GROUNDING_DINO,
    MODEL_FACE,
    MODEL_LLM,
    ModelLease,
    ModelLoadError,
    ModelManager,
    get_model_manager,
)

__all__ = [
    "MODEL_DEIMV2",
    "MODEL_GROUNDING_DINO",
    "MODEL_FACE",
    "MODEL_LLM",
    "ModelLease",
    "ModelLoadError",
    "ModelManager",
    "get_model_manager",
]
