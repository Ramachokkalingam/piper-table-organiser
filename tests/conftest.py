import shutil
from pathlib import Path

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "organiser" / "config"


@pytest.fixture
def cfg_dir(tmp_path):
    """A private copy of the hand-written config files (no calibration, no learned items, no pictures)."""
    target = tmp_path / "config"
    target.mkdir()
    for name in ("settings.yaml", "items.yaml", "layout.yaml"):
        shutil.copy(CONFIG / name, target / name)
    return target


@pytest.fixture
def make_org(cfg_dir, tmp_path):
    """Factory for a simulated organiser on the private config copy, with an instant fake arm."""
    from organiser.app import Organiser
    from organiser.config import load_config

    def make(**kwargs):
        org = Organiser(load_config(cfg_dir), sim=True, voice=False, log_dir=tmp_path / "logs", **kwargs)
        org.arm.step_delay = 0.0
        org.perception.refresh(2)
        org.planner.label_states()
        return org
    return make
