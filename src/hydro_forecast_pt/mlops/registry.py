"""File-based model registry: every monthly version is kept, one is deployed."""
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import joblib

from ..forecasting import MODEL_PATH
from ..hourly import HOURLY_PATH

FILES = {"weekly.joblib": MODEL_PATH.name, "hourly.joblib": HOURLY_PATH.name}


class ModelRegistry:
    """Versions live in models/registry/<version>/; the API reads the copies in models/."""

    def __init__(self, models_dir: Path = MODEL_PATH.parent):
        self.models_dir = Path(models_dir)
        self.root = self.models_dir / "registry"
        self.root.mkdir(parents=True, exist_ok=True)
        self._state = self.root / "deployed.json"

    def versions(self) -> List[str]:
        return sorted(p.parent.name for p in self.root.glob("*/metadata.json"))

    def deployed(self) -> Optional[str]:
        return self._read_history()[-1] if self._read_history() else None

    def _read_history(self) -> List[str]:
        """Deployed versions in order, without any that have been deleted."""
        history = json.loads(self._state.read_text()) if self._state.exists() else []
        return [version for version in history if version in self.versions()]

    def new_version(self, day: str) -> str:
        taken, version, n = set(self.versions()), day, 2
        while version in taken:
            version, n = f"{day}.{n}", n + 1
        return version

    def register(self, version: str, weekly, hourly, metadata: Dict) -> Path:
        folder = self.root / version
        folder.mkdir()
        joblib.dump(weekly, folder / "weekly.joblib", compress=3)
        joblib.dump(hourly, folder / "hourly.joblib", compress=3)
        # Written last: a folder without metadata is an incomplete version.
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        return folder

    def _copy_live(self, version: str) -> None:
        if version not in self.versions():
            raise ValueError(f"Unknown version '{version}'. Available: {self.versions()}")
        for source, live in FILES.items():
            partial = self.models_dir / f"{live}.tmp"
            shutil.copyfile(self.root / version / source, partial)
            os.replace(partial, self.models_dir / live)

    def promote(self, version: str) -> None:
        self._copy_live(version)
        self._state.write_text(json.dumps([*self._read_history(), version]))

    def rollback(self) -> str:
        history = self._read_history()
        if len(history) < 2:
            raise ValueError("No earlier version to roll back to")
        self._copy_live(history[-2])
        self._state.write_text(json.dumps(history[:-1]))
        return history[-2]
