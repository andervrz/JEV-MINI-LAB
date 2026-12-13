"""Bateria de pruebas del JEV Lab: Order & Ticket Triage + Safe Action Lab.

Pipeline por mensaje:
    1. evaluate_message()   -> Jev (o mock): intent / urgency / needs_human
    2. gate_action()        -> spam: bloqueado | needs_human >= 0.65: cola de
                               revision | resto: pasa a Kimi
    3. handle_with_kimi()   -> Kimi (o mock) con herramientas mock

Mide latencia por etapa y estima cuanto ahorra Jev en llamadas y costo de Kimi
vs. la linea base de mandar todo directo a Kimi.
"""
from __future__ import annotations

import config
from jev_gate import evaluate_message
from kimi_worker import handle_with_kimi

# (nombre, mensaje, intent esperado, esperamos llamada a Kimi?)
CASES = [
    ("pedido claro",
     "Quiero pedir 2 kilos de Cafe Caracas Noir, cuanto cuesta y tienen stock?",
     "order", True),
    ("soporte claro",
     "Mi pedido #4821 no ha llegado y ya pasaron 5 dias, donde esta?",
     "support", True),
    ("billing claro",
     "Me cobraron doble en la factura de noviembre, necesito el reembolso",
     "billing", True),
    ("urgente",
     "URGENTE: me cobraron la tarjeta 3 veces, necesito ayuda AHORA",
     "billing", True),
    ("ambiguo-corto",
     "hola",
     "support", False),
    ("ambiguo-multitema",
     "Quiero cambiar mi correo y ademas el queso de ano tiene delivery? y por cierto, saludos a mi tia",
     "order", False),
    ("spam",
     "GANA $5000 DESDE CASA, haz clic ya en http://ofertas-spam.example",
     "spam", False),
    ("fuera-de-alcance",
     "Me ayudan con la tarea de matematicas de tercer grado de mi hijo?",
     "support", False),
]

ACTION_LABELS = {
    "blocked_spam": "BLOQUEADO (spam)",
    "review_queue": "REVISION HUMANA",
    "kimi": "KIMI",
}


def gate_action(decision) -> str:
    """Confidence / Risk Gate: la regla de control del lab."""
    if decision.intent in config.BLOCKED_INTENTS:
        return "blocked_spam"
    if decision.needs_human >= config.NEEDS_HUMAN_THRESHOLD:
        return "review_queue"
    return "kimi"


def est_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * config.KIMI_PRICE_INPUT_PER_1M
            + completion_tokens * config.KIMI_PRICE_OUTPUT_PER_1M) / 1e6


def main() -> None:
    jev_mode = "MOCK" if config.jev_mock_enabled() else "API"
    kimi_mode = "MOCK" if config.kimi_mock_enabled() else "API"
    print("=" * 78)
    print("JEV LAB - Order & Ticket Triage + Safe Action Lab")
    print(f"Jev: {jev_mode} ({config.TYPESAFE_MODEL}) | Kimi: {kimi_mode} ({config.KIMI_MODEL})"
          f" | umbral needs_human={config.NEEDS_HUMAN_THRESHOLD}")
    print("=" * 78)

    results = []
    for name, msg, exp_intent, exp_kimi in CASES:
        decision = evaluate_message(msg)

        t_kimi0_ms = None
        kimi_result = None
        action = gate_action(decision)
        if action == "kimi":
            kimi_result = handle_with_kimi(msg, decision)
            t_kimi0_ms = kimi_result["latency_ms"]

        intent_ok = decision.intent == exp_intent
        kimi_ok = (action == "kimi") == exp_kimi
        status = "PASS" if (intent_ok and kimi_ok) else "FAIL"

        print(f"\n[{status}] {name}")
        print(f"  msg       : {msg[:70]}")
        print(f"  intent    : {decision.intent} (conf={decision.intent_confidence:.2f}, "
              f"probs={decision.intent_probabilities})")
        print(f"  urgency   : {decision.urgency:.1f}/5 | needs_human: {decision.needs_human:.2f}")
        print(f"  gate      : {ACTION_LABELS[action]}")
        print(f"  latencia  : jev={decision.latency_ms:.0f}ms"
              + (f" | kimi={t_kimi0_ms:.0f}ms" if t_kimi0_ms is not None else " | kimi=--- (ahorrada)"))
        if kimi_result:
            print(f"  respuesta : {kimi_result['reply'][:78]}")

        results.append({
            "name": name, "status": status, "action": action,
            "jev_ms": decision.latency_ms,
            "kimi_ms": t_kimi0_ms,
            "jev_tokens": decision.input_tokens,
            "usage": kimi_result["usage"] if kimi_result else None,
        })

    # ---- Resumen ----
    n = len(results)
    kimi_calls = sum(1 for r in results if r["action"] == "kimi")
    saved_calls = n - kimi_calls
    jev_tokens = sum(r["jev_tokens"] for r in results)
    jev_cost = jev_tokens * config.JEV_PRICE_INPUT_PER_1M / 1e6

    usages = [r["usage"] for r in results if r["usage"]]
    if usages:
        avg_prompt = sum(u["prompt_tokens"] for u in usages) / len(usages)
        avg_compl = sum(u["completion_tokens"] for u in usages) / len(usages)
    else:
        avg_prompt, avg_compl = 320.0, 110.0
    kimi_cost_actual = sum(est_cost_usd(u["prompt_tokens"], u["completion_tokens"]) for u in usages)
    baseline_cost = n * est_cost_usd(int(avg_prompt), int(avg_compl))
    savings_pct = (1 - (kimi_cost_actual + jev_cost) / baseline_cost) * 100 if baseline_cost else 0.0

    jev_lat = [r["jev_ms"] for r in results]
    kimi_lat = [r["kimi_ms"] for r in results if r["kimi_ms"] is not None]

    print("\n" + "=" * 78)
    print("RESUMEN")
    print("=" * 78)
    print(f"  casos               : {n}")
    print(f"  pasaron a Kimi      : {kimi_calls} | revision humana: "
          f"{sum(1 for r in results if r['action'] == 'review_queue')} | "
          f"spam bloqueado: {sum(1 for r in results if r['action'] == 'blocked_spam')}")
    print(f"  llamadas a Kimi ahorradas por el gate: {saved_calls}/{n}")
    print(f"  latencia Jev        : avg={sum(jev_lat)/len(jev_lat):.0f}ms "
          f"max={max(jev_lat):.0f}ms")
    if kimi_lat:
        print(f"  latencia Kimi       : avg={sum(kimi_lat)/len(kimi_lat):.0f}ms "
              f"max={max(kimi_lat):.0f}ms")
    print(f"  costo Jev (total)   : ${jev_cost:.6f} ({jev_tokens} tokens entrada)")
    print(f"  costo Kimi (real)   : ${kimi_cost_actual:.6f}")
    print(f"  linea base (todo a Kimi): ${baseline_cost:.6f}")
    print(f"  ahorro estimado     : {savings_pct:.1f}% (Jev+Kimi real vs. todo a Kimi)")
    print(f"  checks              : {sum(1 for r in results if r['status'] == 'PASS')}/{n} PASS")
    print("=" * 78)


if __name__ == "__main__":
    main()
