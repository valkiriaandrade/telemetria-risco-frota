import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TELEMETRIA_CHAVE_HMAC", "chave-de-teste")


def _pontos(lats, lons, t0=1_700_000_000, passo=2, vel=None, ign=None, veic="V1"):
    n = len(lats)
    ts = pd.to_datetime(t0 + np.arange(n) * passo, unit="s", utc=True)
    return pd.DataFrame({
        "veiculo_id": veic, "motorista_id": "D1", "ts": ts, "t": t0 + np.arange(n) * passo,
        "lat": lats, "lon": lons, "lat_suave": lats, "lon_suave": lons,
        "velocidade_kmh": vel if vel is not None else np.full(n, 40.0),
        "hdop": 1.0, "ignicao": ign if ign is not None else np.ones(n, int), "direcao": 0.0,
    })


@pytest.fixture
def fabrica_pontos():
    return _pontos
