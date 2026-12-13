"""Jev gate: una sola llamada System One devuelve la decision de triage tipada.

Paso 1 del lab. Jev evalua el mensaje entrante con 3 preguntas en paralelo
(misma state, un solo forward pass):

    intent       Choice -> order | support | billing | spam
    urgency      Score  -> posicion 1..5 sobre niveles definidos por nosotros
    needs_human  Noul   -> P(ambiguedad o riesgo) en [0, 1]

Sin TYPESAFE_API_KEY (o MOCK_JEV=1) se usa un evaluador mock deterministico
basado en heuristicas, que replica la misma forma de salida.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field

import requests

import config


@dataclass
class GateDecision:
    intent: str                       # order | support | billing | spam
    intent_probabilities: dict        # distribucion sobre las 4 opciones
    intent_confidence: float
    urgency: float                    # posicion sobre los niveles (puede ser 2.5)
    urgency_legend: list
    needs_human: float                # 0..1
    input_tokens: int = 0
    latency_ms: float = 0.0
    mock: bool = False

    def to_gate_payload(self) -> dict:
        """Contexto compacto que se le pasa a Kimi si pasa el filtro."""
        return {
            "intent": self.intent,
            "urgency": round(self.urgency, 2),
            "needs_human": round(self.needs_human, 2),
        }


# Las preguntas se evaluan en paralelo contra el mismo state.
# Doc: https://docs.typesafe.ai/api/system-one
QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": (
            "What is the main intent of this incoming customer message? "
            "'order': wants to buy, reserve, or ask about products, stock or prices. "
            "'support': a problem or help request about an order, ticket or technical issue. "
            "'billing': charges, invoices, payments or refunds. "
            "'spam': unsolicited advertising, scams or irrelevant promotions."
        ),
        "criteria": {
            "order": "The customer wants to buy, reserve, or ask about products, stock or prices.",
            "support": "The customer reports a problem or asks for help with an order, ticket or technical issue.",
            "billing": "The message is about charges, invoices, payments or refunds.",
            "spam": "Unsolicited advertising, scam, or irrelevant promotional content.",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is it for the business to act on this message?",
        "criteria": [
            "1 - Not urgent: general question, no time pressure.",
            "2 - Low: mild inconvenience, can wait a day.",
            "3 - Medium: the customer expects an answer within hours.",
            "4 - High: an active problem affecting the customer right now.",
            "5 - Critical: emergency, money at risk, or a very upset customer demanding immediate action.",
        ],
    },
    "needs_human": {
        "type": "noul",
        "instructions": (
            "Does this message contain ambiguity, multiple unrelated requests, "
            "missing critical information, or any risk (legal, money, safety) "
            "that makes it unsafe for an automated assistant to answer it "
            "without human review?"
        ),
        "criteria": {
            "true": "Ambiguous, multi-topic, missing key data, or risky to automate.",
            "false": "A clear single request that automation can handle safely.",
        },
    },
}


_MOCK_WARNED = [False]


def _warn_mock_once() -> None:
    if not _MOCK_WARNED[0]:
        _MOCK_WARNED[0] = True
        print("\n*** JEV MOCK MODE: heuristic classifier, NOT the real Jev API ***\n")


def evaluate_message(text: str) -> GateDecision:
    """Decide con Jev (o mock) el triage del mensaje. Nunca genera texto."""
    if config.jev_mock_enabled():
        _warn_mock_once()
        return _mock_evaluate(text)

    payload = {
        "model": config.TYPESAFE_MODEL,
        "state": {"incoming_message": text},
        "questions": QUESTIONS,
    }
    t0 = time.perf_counter()
    resp = requests.post(
        f"{config.TYPESAFE_BASE_URL}/systemone",
        headers={
            "Authorization": f"Bearer {config.TYPESAFE_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=config.REQUEST_TIMEOUT,
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    data = resp.json()
    a = data["answers"]
    usage = data.get("usage", {})
    return GateDecision(
        intent=a["intent"]["choice"],
        intent_probabilities=a["intent"].get("probabilities", {}),
        intent_confidence=a["intent"].get("confidence", 0.0),
        urgency=a["urgency"]["score"],
        urgency_legend=a["urgency"].get("legend", []),
        needs_human=a["needs_human"]["noul"],
        input_tokens=usage.get("input_tokens", 0),
        latency_ms=latency_ms,
        mock=False,
    )


# --------------------------------------------------------------------------
# Modo mock: clasificador heuristico deterministico (misma forma de salida).
# Sirve para desarrollar y probar el gate sin gastar creditos.
# --------------------------------------------------------------------------

_SPAM_RE = re.compile(
    r"(?i)(gan[áa]\s*(\$|dinero)|clic\s+aqu[ií]|https?://\S+|premio|loter[ií]a|cripto|desde casa)"
)
_BILLING_WORDS = ("cobr", "factura", "reembolso", "pago", "pagó", "tarjeta", "doble", "cargo")
_SUPPORT_WORDS = ("ayuda", "pedido", "no funciona", "problema", "devolución", "reclamo", "queja", "averí")
_ORDER_WORDS = ("quiero", "pedir", "comprar", "precio", "cuesta", "stock", "disponible", "tienen", "reservar", "delivery")
_SPECIFIC_SUPPORT = ("no lleg", "no funciona", "problema", "pedido", "ticket", "devoluc", "reclamo", "queja", "averí")
_AMBIG_MARKERS = ("no sé", "no se ", "quizás", "quizas", "tal vez", "ni idea")
_SENSITIVE_RE = re.compile(r"(?i)(cambiar|actualizar)[\w\s]{0,25}(correo|contraseñ|datos|dirección)")
_URGENCY_BOOST_RE = re.compile(r"(?i)(urgente|ahora|inmediat|emergenc|crític|ya pasaron)")

_SPAM_RE = re.compile(
    _SPAM_RE.pattern[:-1]
    + r"|click here|you won|free money|work from home|crypto|lottery|prize|win\s*\$)"
)
_BILLING_WORDS += ("charged", "invoice", "refund", "payment", "card", "double", "billing")
_SUPPORT_WORDS += ("help", "my order", "not working", "problem", "return", "complaint", "broken",
                   "not arrived", "hasn't arrived", "where is")
_ORDER_WORDS += ("to order", "to buy", "price", "how much", "cost", "in stock", "available",
                 "do you have", "reserve", "delivery")
_SPECIFIC_SUPPORT += ("not arrived", "hasn't arrived", "not working", "problem", "ticket",
                      "my order", "return", "complaint", "broken")
_AMBIG_MARKERS += ("i don't know", "maybe", "not sure", "no idea")
_SENSITIVE_RE = re.compile(
    r"(?i)(cambiar|actualizar|change|update)[\w\s]{0,25}"
    r"(correo|contraseñ|datos|dirección|email|password|address|details)"
)
_URGENCY_BOOST_RE = re.compile(
    r"(?i)(urgente|ahora|inmediat|emergenc|crític|ya pasaron|urgent|right now|asap|immediately|emergency|critical)"
)


def _h(text: str, salt: int = 0) -> int:
    return int(hashlib.md5(f"{salt}:{text}".encode()).hexdigest(), 16)


def _mock_evaluate(text: str) -> GateDecision:
    t = text.lower()
    latency = 70 + (_h(text) % 351)  # 70-420 ms simulados

    hits = {
        "spam": len(_SPAM_RE.findall(t)),
        "billing": sum(1 for w in _BILLING_WORDS if w in t),
        "support": sum(1 for w in _SUPPORT_WORDS if w in t),
        "order": sum(1 for w in _ORDER_WORDS if w in t),
    }
    best = max(hits, key=lambda k: hits[k])
    intent = best if hits[best] > 0 else "support"  # fallback: lo deriva a revision por needs_human

    nh = 0.12
    n_groups = sum(1 for v in hits.values() if v > 0)
    if n_groups >= 2:
        # multitopico real solo si el mejor grupo no domina 2x1
        second = sorted((v for k, v in hits.items() if k != best), reverse=True)[0]
        if hits[best] < 2 * second:
            nh += 0.35
    if len(re.findall(r"\w+", t)) < 4:
        nh += 0.40                                        # demasiado corto/vago
    clauses = [c for c in re.split(r"(?i)(?:\s+y\s+|\s+and\s+|\bademás\b|\balso\b|\btambién\b|\bpor cierto\b|\bby the way\b)", t) if c.strip()]
    if len(clauses) >= 3:
        nh += 0.35                                        # varios temas en un mensaje
    if _SENSITIVE_RE.search(t):
        nh += 0.20                                        # cambio de datos sensibles
    if n_groups == 0:
        nh += 0.55                                        # fuera de dominio
    if intent == "support" and hits["support"] > 0 and not any(w in t for w in _SPECIFIC_SUPPORT):
        nh += 0.60                                        # "ayuda" generica sin caso concreto
    if any(m in t for m in _AMBIG_MARKERS):
        nh += 0.25
    needs_human = min(0.97, nh)

    base_urgency = {"spam": 1, "order": 2, "billing": 2, "support": 3}[intent]
    urgency = min(5, base_urgency + (2 if _URGENCY_BOOST_RE.search(t) else 0))

    p_best = 0.55 + (_h(text, salt=1) % 26) / 100.0       # 0.55-0.80
    others = [k for k in hits if k != intent]
    rest = (1 - p_best) / len(others)
    probabilities = {intent: round(p_best, 4)}
    probabilities.update({k: round(rest, 4) for k in others})

    return GateDecision(
        intent=intent,
        intent_probabilities=probabilities,
        intent_confidence=round(p_best - rest, 4),
        urgency=float(urgency),
        urgency_legend=[str(i) for i in range(1, 6)],
        needs_human=round(needs_human, 4),
        input_tokens=len(text) // 4 + 210,
        latency_ms=float(latency),
        mock=True,
    )
