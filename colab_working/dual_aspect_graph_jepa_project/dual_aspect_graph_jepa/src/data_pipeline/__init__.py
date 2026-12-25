"""
Phase 4.6B Scalable Dataset Expansion, Run Splitting, and Audit Package.
"""

from src.data_pipeline.dataset_auditor import DatasetAuditor
from src.data_pipeline.expansion_config import DatasetExpansionConfig, PRESET_SCALES
from src.data_pipeline.scalable_generator import (
    ScalableBehaviorGenerator,
    SimulationRunRecord,
)
from src.data_pipeline.split_manager import RunSplitManager, SplitDatasetResult

__all__ = [
    "PRESET_SCALES",
    "DatasetExpansionConfig",
    "SimulationRunRecord",
    "ScalableBehaviorGenerator",
    "SplitDatasetResult",
    "RunSplitManager",
    "DatasetAuditor",
]
