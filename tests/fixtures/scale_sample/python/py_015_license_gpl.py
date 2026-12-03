"""Legacy toolbox helpers kept for backwards compatibility."""
import shutil
from pathlib import Path


def copy_tree(source: str, target: str) -> int:
    """Copy every file under ``source`` into ``target``, returning the count."""
    source_path = Path(source)
    target_path = Path(target)
    target_path.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in source_path.rglob("*"):
        if item.is_file():
            destination = target_path / item.relative_to(source_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
            copied += 1
    return copied
