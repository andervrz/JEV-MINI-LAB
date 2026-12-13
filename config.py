"""Config central del JEV Lab: Order & Ticket Triage + Safe Action Lab.

Uso real:
    export TYPESAFE_API_KEY="ts-..."          # console.typesafe.ai
    export KIMI_API_KEY="sk-..."              # platform.kimi.ai (o MOONSHOT_API_KEY)
    python run_lab.py

Sin keys, el lab corre en MODO MOCK: Jev y/o Kimi se simulan localmente
para validar la logica del gate sin gastar creditos.
"""
from __future__ import annotations

import os

# --- Credenciales ---
TYPESAFE_API_KEY = os.environ.get("TYPESAFE_API_KEY", "")
KIMI_API_KEY = os.environ.get("KIMI_API_KEY") or os.environ.get("MOONSHOT_API_KEY", "")

# --- Endpoints y modelos ---
TYPESAFE_BASE_URL = os.environ.get("TYPESAFE_BASE_URL", "https://api.typesafe.ai/v1")
TYPESAFE_MODEL = os.environ.get("TYPESAFE_MODEL", "jev-latest")  # alias: jev-1.13.0

KIMI_BASE_URL = os.environ.get("KIMI_BASE_URL", "https://api.moonshot.ai/v1")
KIMI_MODEL = os.environ.get("KIMI_MODEL", "kimi-k3")  # alternativas: kimi-k3.1-pro

# --- Regla de control (Confidence / Risk Gate) ---
# needs_human >= umbral  -> cola de revision (sin llamar a Kimi)
# intent == spam         -> bloqueado (sin llamar a Kimi)
NEEDS_HUMAN_THRESHOLD = float(os.environ.get("NEEDS_HUMAN_THRESHOLD", "0.65"))
BLOCKED_INTENTS = frozenset({"spam"})

REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "30"))

# --- Strict mode and extra gate settings ---
# LOW_CONFIDENCE_THRESHOLD: intent confidence below this -> human review
# KIMI_MIN_GAP_S: minimum seconds between Kimi calls (kimi-k3 limit: 3 RPM)
LOW_CONFIDENCE_THRESHOLD = float(os.environ.get("LOW_CONFIDENCE_THRESHOLD", "0.5"))
SPAM_BLOCK_CONFIDENCE = float(os.environ.get("SPAM_BLOCK_CONFIDENCE", "0.8"))
KIMI_MIN_GAP_S = float(os.environ.get("KIMI_MIN_GAP_S", "21"))

# --- Precios por 1M de tokens (para el reporte de ahorro; verificar vigencia) ---
JEV_PRICE_INPUT_PER_1M = 0.042    # Jev cobra solo entrada; la salida es gratis
KIMI_PRICE_INPUT_PER_1M = 3.00   # kimi-k3
KIMI_PRICE_OUTPUT_PER_1M = 15.00


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


FORCE_ALL_MOCK = _truthy("MOCK_ALL")


def jev_mock_enabled() -> bool:
    return FORCE_ALL_MOCK or _truthy("MOCK_JEV") or not TYPESAFE_API_KEY


def kimi_mock_enabled() -> bool:
    return FORCE_ALL_MOCK or _truthy("MOCK_KIMI") or not KIMI_API_KEY


REQUIRE_APIS = _truthy("REQUIRE_APIS")


def check_required_apis() -> None:
    """With REQUIRE_APIS=1, stop if any API key is missing or a mock is forced."""
    if not REQUIRE_APIS:
        return
    problems = []
    if jev_mock_enabled():
        problems.append("Jev (TYPESAFE_API_KEY missing or MOCK_JEV/MOCK_ALL set)")
    if kimi_mock_enabled():
        problems.append("Kimi (KIMI_API_KEY missing or MOCK_KIMI/MOCK_ALL set)")
    if problems:
        raise SystemExit("REQUIRE_APIS=1 but mock mode would be used for: " + "; ".join(problems))
