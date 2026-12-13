"""Worker Kimi: redacta la respuesta final con herramientas locales mock.

Paso 3 del lab (solo si el gate de Jev deja pasar el mensaje).
Kimi consulta 1-2 herramientas mock y redacta una respuesta clara y
accionable en espanol. Nunca inventa precios, stock ni estados: todo sale
de las funciones locales.
"""
from __future__ import annotations

import json
import re
import time

import requests

import config

MAX_TOOL_ROUNDS = 3

SYSTEM_PROMPT = (
    "Eres el asistente virtual de una tienda online venezolana. "
    "Respondes en el mismo idioma en que escribe el cliente (espanol o ingles), claro, corto y accionable (maximo 5 lineas). "
    "Usa las herramientas disponibles para consultar catalogo y pedidos: "
    "nunca inventes precios, stock ni estados de pedido. "
    "Si la consulta escapa a las herramientas, dilo honestamente y deriva "
    "a un agente humano."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_catalog",
            "description": "Search the product catalog. Returns name, price in USD and stock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Product name or keywords, e.g. 'cafe' or 'queso de ano'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_ticket_status",
            "description": "Check the status of an order or support ticket by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "Order or ticket id, e.g. '4821' or 'A-104'.",
                    }
                },
                "required": ["ticket_id"],
            },
        },
    },
]


# --- Herramientas mock (en produccion: reemplazar por DB/API reales) ---

MOCK_CATALOG = [
    {"name": "Cafe Caracas Noir 1kg", "price_usd": 12.50, "stock": 34},
    {"name": "Cafe Caracas Noir 500g", "price_usd": 7.00, "stock": 51},
    {"name": "Queso de ano 500g", "price_usd": 9.25, "stock": 12},
    {"name": "Jamon endiablado 250g", "price_usd": 6.80, "stock": 40},
    {"name": "Cafetera greca 6 tazas", "price_usd": 18.90, "stock": 7},
]

MOCK_TICKETS = {
    "4821": {"status": "en transito", "carrier": "MRW", "eta_days": 2, "items": 2},
    "A-104": {"status": "entregado", "delivered_on": "2026-12-02", "items": 1},
    "5510": {"status": "en preparacion", "eta_days": 4, "items": 3},
}


_ALIASES = {
    "Cafe Caracas Noir 1kg": "coffee",
    "Cafe Caracas Noir 500g": "coffee",
    "Queso de ano 500g": "cheese",
    "Jamon endiablado 250g": "ham spread deviled",
    "Cafetera greca 6 tazas": "coffee maker moka pot cups",
}


def _haystack(p: dict) -> str:
    return (p["name"] + " " + _ALIASES.get(p["name"], "")).lower()


def lookup_catalog(query: str) -> dict:
    tokens = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2]
    hits = [p for p in MOCK_CATALOG if all(tok in _haystack(p) for tok in tokens)]
    if not hits:
        hits = [p for p in MOCK_CATALOG if any(tok in _haystack(p) for tok in tokens)]
    return {"results": hits[:5]} if hits else {"results": [], "note": "sin coincidencias en el catalogo"}


def check_ticket_status(ticket_id: str) -> dict:
    key = ticket_id.strip().lstrip("#").upper()
    return MOCK_TICKETS.get(key) or {"error": f"ticket {ticket_id} no encontrado"}


_TOOL_DISPATCH = {"lookup_catalog": lookup_catalog, "check_ticket_status": check_ticket_status}


def handle_with_kimi(text: str, decision) -> dict:
    """Devuelve {'reply', 'usage', 'latency_ms', 'mock'}."""
    if config.kimi_mock_enabled():
        return _mock_handle(text, decision)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"[triage: {json.dumps(decision.to_gate_payload(), ensure_ascii=False)}] {text}"},
    ]
    t0 = time.perf_counter()
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    for _ in range(MAX_TOOL_ROUNDS):
        payload = {
            "model": config.KIMI_MODEL,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
        }
        resp = _post_kimi(
            f"{config.KIMI_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {config.KIMI_API_KEY}"},
            json=payload,
            timeout=config.REQUEST_TIMEOUT,
        )
        if not resp.ok: print(resp.status_code, resp.text)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        u = data.get("usage", {})
        usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        usage["completion_tokens"] += u.get("completion_tokens", 0)

        if msg.get("tool_calls"):
            messages.append(msg)
            for call in msg["tool_calls"]:
                fn = call["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    result = _TOOL_DISPATCH[fn["name"]](**args)
                except Exception as exc:  # la herramienta nunca debe tumbar el worker
                    result = {"error": f"{fn['name']}: {exc}"}
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": fn["name"],
                    "content": json.dumps(result, ensure_ascii=False),
                })
            continue

        latency_ms = (time.perf_counter() - t0) * 1000
        return {"reply": msg.get("content", ""), "usage": usage, "latency_ms": latency_ms, "mock": False}

    raise RuntimeError(f"Kimi excedio MAX_TOOL_ROUNDS={MAX_TOOL_ROUNDS}")


# --- Modo mock: respuesta templada usando las mismas herramientas ---


def _h(text: str, salt: int = 0) -> int:
    import hashlib
    return int(hashlib.md5(f"{salt}:{text}".encode()).hexdigest(), 16)

_STOPWORDS = {
    "quiero", "pedir", "comprar", "precio", "cuesta", "stock", "tienen", "hola", "buenas",
    "favor", "por", "favor", "los", "las", "del", "para", "con", "kilos", "kilo", "cuanto",
    "cuantos", "cuantas", "necesito", "favor", "gracias", "mi", "me", "de", "la", "el", "en",
}


_STOPWORDS_EN = {
    "i", "want", "to", "order", "kg", "kilo", "kilos", "of", "how", "much", "is", "it", "the",
    "a", "an", "you", "do", "have", "in", "stock", "price", "cost", "does", "please", "can",
    "get", "buy", "need", "there", "for", "and", "me", "my", "hi", "hello", "thanks",
    "available", "reserve", "delivery",
}
_ES_RE = re.compile(
    r"(?i)[áéíóúñ¿¡]|\b(hola|quiero|pedido|cuesta|cuanto|tienen|necesito|donde|cobraron|factura|gracias)\b"
)


def _looks_spanish(text: str) -> bool:
    return bool(_ES_RE.search(text))


def _mock_handle(text: str, decision) -> dict:
    intent = decision.intent
    es = _looks_spanish(text)
    if intent == "order":
        stop = _STOPWORDS | _STOPWORDS_EN
        tokens = [w for w in re.findall(r"[a-z0-9áéíóúñü]+", text.lower()) if w not in stop]
        result = lookup_catalog(" ".join(tokens))
        if result["results"]:
            lines = "; ".join(
                f'{p["name"]}: ${p["price_usd"]:.2f} (stock {p["stock"]})' for p in result["results"]
            )
            reply = (f"Esto encontre en el catalogo: {lines}. Cuantas unidades quieres?" if es
                     else f"Here is what I found in the catalog: {lines}. How many units do you need?")
        else:
            reply = ("No encontre ese producto en el catalogo. Un agente puede confirmarte disponibilidad." if es
                     else "I could not find that product in the catalog. An agent can confirm availability.")
    elif intent == "support":
        m = re.search(r"#?([A-Za-z]?-?\d{3,})", text)
        if m:
            tid = m.group(1)
            info = check_ticket_status(tid)
            if "error" in info:
                reply = (f"No encuentro el pedido {tid} en el sistema. Verifica el numero o te derivo con un agente." if es
                         else f"I cannot find order {tid} in the system. Please check the number or I will hand you to an agent.")
            elif info["status"] == "en transito":
                reply = (f'Tu pedido esta en transito con {info["carrier"]}, llega en ~{info["eta_days"]} dias ({info["items"]} articulos).' if es
                         else f'Your order is in transit with {info["carrier"]}, arriving in ~{info["eta_days"]} days ({info["items"]} items).')
            elif info["status"] == "entregado":
                reply = (f'Ese pedido fue entregado el {info["delivered_on"]}. Si no lo recibiste, abro un reclamo ahora mismo.' if es
                         else f'That order was delivered on {info["delivered_on"]}. If you did not receive it, I will open a claim right now.')
            else:
                reply = (f'Tu pedido esta en preparacion, sale en ~{info["eta_days"]} dias.' if es
                         else f'Your order is being prepared and ships in ~{info["eta_days"]} days.')
        else:
            reply = ("Para revisar tu caso necesito el numero de pedido o ticket (ej. #4821)." if es
                     else "To check your case I need the order or ticket number (e.g. #4821).")
    elif intent == "billing":
        reply = ("Registre tu caso de cobro con prioridad alta. Lo escalare con un agente para "
                 "verificar el reembolso y te confirmo por correo hoy mismo." if es
                 else "I logged your billing case as high priority. I will escalate it to an agent "
                      "to verify the refund and confirm by email today.")
    else:
        reply = ("Puedo ayudarte con pedidos, catalogo y estados de tickets. Para lo demas te derivo con un agente." if es
                 else "I can help with orders, the catalog and ticket status. For anything else I will hand you to an agent.")

    latency = 900 + (_h(text, salt=7) % 601)  # 900-1500 ms simulados
    usage = {
        "prompt_tokens": (len(SYSTEM_PROMPT) + len(text)) // 4 + 180,
        "completion_tokens": 100 + (_h(text, salt=8) % 41),
    }
    return {"reply": reply, "usage": usage, "latency_ms": float(latency), "mock": True}


# --- Throttle + reintento para el limite de 3 RPM de kimi-k3 ---
_LAST_CALL = [0.0]
_MIN_GAP_S = config.KIMI_MIN_GAP_S


def _post_kimi(url, **kwargs):
    for attempt in range(4):
        wait = _MIN_GAP_S - (time.time() - _LAST_CALL[0])
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL[0] = time.time()
        try:
            resp = requests.post(url, **kwargs)
        except requests.exceptions.RequestException as exc:
            print(f"  [network error: {type(exc).__name__}, retry {attempt + 1}/3 in 10s]")
            if attempt == 3:
                raise
            time.sleep(10)
            continue
        if resp.status_code != 429:
            return resp
        print(f"  [429 rate limit, reintento {attempt + 1}/3 en 30s]")
        time.sleep(30)
    return resp
