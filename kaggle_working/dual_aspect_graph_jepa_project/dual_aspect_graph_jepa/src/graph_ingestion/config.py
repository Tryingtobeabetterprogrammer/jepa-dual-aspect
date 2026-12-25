"""
Shared Configuration for Phase 2 Behavior Simulation & Graph Ingestion.
Ensures consistent seeds, event counts, and non-destructive output paths.
"""

from dataclasses import dataclass
import os
from typing import Optional


@dataclass(frozen=True)
class Phase2Config:
    seed: int = 42
    num_normal: int = 50
    num_suspicious: int = 15
    generation_mode: str = "interleaved"
    raw_dir: str = os.path.join("data", "raw")
    processed_dir: str = os.path.join("data", "processed")
    output_csv: Optional[str] = None
    output_image: Optional[str] = None
    overwrite: bool = False

    def resolve_csv_path(self, project_root: str = ".") -> str:
        if self.output_csv:
            return (
                self.output_csv
                if os.path.isabs(self.output_csv)
                else os.path.join(project_root, self.output_csv)
            )
        mode_tag = f"_{self.generation_mode}" if self.generation_mode != "sequential" else ""
        filename = (
            f"cyber_behavior_events{mode_tag}_seed{self.seed}"
            f"_n{self.num_normal}_s{self.num_suspicious}.csv"
        )
        return os.path.join(project_root, self.raw_dir, filename)

    def resolve_image_path(self, project_root: str = ".") -> str:
        if self.output_image:
            return (
                self.output_image
                if os.path.isabs(self.output_image)
                else os.path.join(project_root, self.output_image)
            )
        mode_tag = f"_{self.generation_mode}" if self.generation_mode != "sequential" else ""
        filename = (
            f"behavior_graph{mode_tag}_seed{self.seed}"
            f"_n{self.num_normal}_s{self.num_suspicious}.png"
        )
        return os.path.join(project_root, self.processed_dir, filename)

