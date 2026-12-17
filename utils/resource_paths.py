import os
from pathlib import Path


def resolve_molclr_checkpoint(checkpoint: str = "") -> str:
    """Resolve a local override, configured path, or repository-relative default."""
    location = (
        os.environ.get("MOLCLR_CHECKPOINT")
        or checkpoint
        or "models/frozen_encoders/molclr_gin.pth"
    )
    path = Path(location).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"MolCLR checkpoint not found: {path}. Set MOLCLR_CHECKPOINT to a "
            "trusted checkpoint file, configure representation.brics.molclr_checkpoint "
            "or gnn.checkpoint, or place the weights at "
            "models/frozen_encoders/molclr_gin.pth. Run from the repository root."
        )
    return str(path)
