"""
Phase 4.2 / 4.3 / 4.5 Heterogeneous Graph Encoder & JEPA Objective Package.
"""

from src.models.encoder_config import HeteroEncoderConfig
from src.models.input_projector import TypedInputProjector
from src.models.hgt_encoder import (
    CyberHeteroGraphEncoder,
    HeteroHGTEncoder,
    create_target_encoder,
    update_ema_target_encoder,
)
from src.models.context_target_pair import ContextTargetEncoderPair
from src.models.latent_aggregator import (
    LatentAggregationOutput,
    TypeAwareLatentAggregator,
)
from src.models.jepa_predictor import JEPAPredictor, JEPAPredictorConfig
from src.models.jepa_objective import (
    EmptyTargetPatchError,
    GraphJEPAModule,
    JEPALossResult,
    MaskedHeteroJEPALoss,
)
from src.models.governance_heads import (
    BehavioralIdentityAssuranceEngine,
    BehavioralIdentityHead,
    BehavioralThreatHead,
)

__all__ = [
    "HeteroEncoderConfig",
    "TypedInputProjector",
    "HeteroHGTEncoder",
    "CyberHeteroGraphEncoder",
    "create_target_encoder",
    "update_ema_target_encoder",
    "ContextTargetEncoderPair",
    "LatentAggregationOutput",
    "TypeAwareLatentAggregator",
    "JEPAPredictorConfig",
    "JEPAPredictor",
    "EmptyTargetPatchError",
    "JEPALossResult",
    "MaskedHeteroJEPALoss",
    "GraphJEPAModule",
    "BehavioralThreatHead",
    "BehavioralIdentityHead",
    "BehavioralIdentityAssuranceEngine",
]
