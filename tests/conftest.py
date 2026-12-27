"""Gemeinsame Einstellungen: Wurzelordner im Importpfad, ein BLAS-Thread; Fixtures für die Welt der Demo und eine kleine Welt."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from vjs_world import Welt  # noqa: E402


@pytest.fixture(scope="session")
def welt():
    """Die Welt der Demo: 5 x 4, Abrutschen 0,05, Sturzkosten 20."""
    return Welt()
