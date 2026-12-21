"""
Privacidade (LGPD): pseudonimização na entrada.

Placa e matrícula do motorista são dados pessoais (identificam ou tornam identificável
uma pessoa). Elas são trocadas por um HMAC-SHA256 com chave secreta logo na camada
bronze. A tabela de-para fica num "cofre" fora do data lake e só é usada para
reidentificar com finalidade legítima (ex.: conversa de feedback com o motorista).
"""
import functools
import hashlib
import hmac
import os
import warnings

_CHAVE_PADRAO = "chave-de-desenvolvimento-troque-em-producao"


@functools.lru_cache(maxsize=1)
def _chave() -> bytes:
    chave = os.environ.get("TELEMETRIA_CHAVE_HMAC")
    if not chave:
        warnings.warn("TELEMETRIA_CHAVE_HMAC não definida: usando chave de desenvolvimento.",
                      stacklevel=2)
        chave = _CHAVE_PADRAO
    return chave.encode()


def pseudonimizar(valor: str, prefixo: str = "") -> str:
    """Mesmo valor + mesma chave => mesmo pseudônimo (permite junções), sem ser reversível."""
    dig = hmac.new(_chave(), str(valor).encode(), hashlib.sha256).hexdigest()[:12]
    return f"{prefixo}{dig}"
