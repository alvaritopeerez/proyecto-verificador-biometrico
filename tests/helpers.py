"""Ayudas comunes de los tests: rutas y configuración por defecto."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402


def default_cfg(**sections):
    """Configuración por defecto (sin leer config.toml) con cambios opcionales:
    default_cfg(voz={"umbral_identidad": 0.5})."""
    import copy
    data = copy.deepcopy(config.DEFAULTS)
    config._merge(data, sections)
    from types import SimpleNamespace
    return SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in data.items()})
