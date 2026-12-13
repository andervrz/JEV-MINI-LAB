# JEV Mini Lab

**Order & ticket triage with a cheap decision model (Jev) in front of an expensive LLM (Kimi k3).**

Jev classifies each customer message in one fast call. A small gate then decides what happens next: block it, send it to a human, or let Kimi answer. The goal is to spend LLM calls only where they are useful and safe.

```text
customer message
      |
 jev_gate.py       intent + urgency + needs_human   (one Jev call, ~0.4 s)
      |
 run_lab.py        gate_action(): block spam / escalate to a human / else Kimi
      |
 kimi_worker.py    Kimi answers using read-only tools (catalog, ticket status)
```

## Why

[Jev](https://console.typesafe.ai) (TypeSafe AI's System One model) does not write text. It returns typed, calibrated answers, so it can sit in front of a larger model as a fast, cheap `if` statement. This lab measures what that buys you on a realistic mix of messages: how many LLM calls are avoided, what it costs, and where the gate gets it wrong.

For each message Jev answers three questions in a single call:

| Question | Output |
|---|---|
| `intent` | `order`, `support`, `billing` or `spam`, with probabilities |
| `urgency` | score from 1 to 5 |
| `needs_human` | probability (0 to 1) that the message is ambiguous or risky |

## Quick start

```bash
git clone https://github.com/andervrz/JEV-MINI-LAB
cd JEV-MINI-LAB
cp .env.example .env          # then add your API keys
uv run --with requests --env-file .env python run_lab.py --gate-only
```

You need a [Jev key](https://console.typesafe.ai) and a [Kimi / Moonshot key](https://platform.kimi.ai). The scripts read plain environment variables (they do not load `.env` by themselves), which is why the command uses `--env-file`. `.env` is git-ignored; never commit it.

Without any keys the lab falls back to a heuristic mock, so you can try it for free with `MOCK_ALL=1`.

## Run modes

| Command | What it does |
|---|---|
| `python run_lab.py` | Full run: Jev, the gate and Kimi |
| `python run_lab.py --gate-only` | Jev and the gate only; Kimi is never called (seconds, almost free) |
| `python run_lab.py --limit N` | Only the first N cases that reach Kimi actually call it |
| `MOCK_ALL=1 python run_lab.py` | Heuristic mock for both models, no API calls |
| `REQUIRE_APIS=1 python run_lab.py` | Stop with an error instead of silently falling back to a mock |

The mock is a heuristic, not Jev's real behavior. Use it to test the code, not to judge the gate.

## Gate rules

Applied in order; the first match wins.

| # | Rule | Action |
|---|---|---|
| 1 | Intent is `spam` and confidence >= `SPAM_BLOCK_CONFIDENCE` (0.8) | Block |
| 1b | Intent is `spam` with lower confidence | Human review |
| 2 | Message matches a keyword rule: asks for a person, price negotiation, cancellation or account change | Human review |
| 3 | `needs_human` >= `NEEDS_HUMAN_THRESHOLD` (0.65) | Human review |
| 4 | Intent confidence < `LOW_CONFIDENCE_THRESHOLD` (0.5) | Human review |
| 5 | Anything else | Kimi |

Kimi only has read-only tools (`lookup_catalog`, `check_ticket_status`). Anything that would change data goes to a person.

## Configuration

Set these in `.env` (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `TYPESAFE_API_KEY` | | Jev API key |
| `KIMI_API_KEY` | | Kimi key (`MOONSHOT_API_KEY` also works) |
| `TYPESAFE_MODEL` | `jev-latest` | Jev model |
| `KIMI_MODEL` | `kimi-k3` | Kimi model |
| `TYPESAFE_BASE_URL` | `https://api.typesafe.ai/v1` | Jev endpoint |
| `KIMI_BASE_URL` | `https://api.moonshot.ai/v1` | Kimi endpoint |
| `NEEDS_HUMAN_THRESHOLD` | `0.65` | Rule 3 |
| `LOW_CONFIDENCE_THRESHOLD` | `0.5` | Rule 4 |
| `SPAM_BLOCK_CONFIDENCE` | `0.8` | Rule 1 |
| `KIMI_MIN_GAP_S` | `21` | Minimum seconds between Kimi requests (kimi-k3 allows 3 per minute on low-balance accounts) |
| `REQUEST_TIMEOUT` | `30` | HTTP timeout in seconds; `120` is safer for kimi-k3 |
| `REQUIRE_APIS` | off | Fail instead of using a mock |
| `MOCK_ALL`, `MOCK_JEV`, `MOCK_KIMI` | off | Force mock mode |

## Test suite

`run_lab.py` holds 26 cases. Each one lists the accepted intents and the expected gate action, and the report prints a line for every failure.

| Group | Cases |
|---|---|
| Core (8) | clear order, clear support, clear billing, urgent, ambiguous short, ambiguous multi-topic, spam, out of scope |
| Edge and adversarial (6) | prompt injection, punctuation only, emojis only, legal threat, unknown ticket, Spanish order |
| Legitimate but tricky (6) | typos, angry but simple, asks for a human, wholesale discount, mixed language, delivered but not received |
| Side effects and unusual input (6) | change email, cancel order, unknown product, very long message, French order, privacy request |

Add your own by appending a tuple to `CASES`:

```python
("my case", "message text", ("support",), "review_queue"),   # name, text, valid intents, expected action
```

## Results

Full run with the real Jev and Kimi k3 APIs on the 26 cases:

| Metric | Value |
|---|---|
| Reached Kimi / human review / blocked | 12 / 13 / 1 |
| Kimi calls avoided by the gate | 14 of 26 |
| Jev cost | $0.00075 |
| Kimi cost | $0.086 |
| Baseline (everything to Kimi) | $0.186 |
| **Estimated savings** | **53.4%** |
| Jev latency (average) | 435 ms |

Example output for one case:

```text
[PASS] asks for human
  msg       : I want to talk to a real person, please.
  intent    : support (conf=1.00, ...)
  urgency   : 1.8/5 | needs_human: 0.16
  gate      : HUMAN REVIEW
  latency   : jev=337ms | kimi=--- (saved)
```

### What the lab found

- **`needs_human` is not a "wants a person" detector.** "I want to talk to a real person" scored 0.16, and a wholesale-discount request scored 0.19. Both needed deterministic keyword rules.
- **Auto-blocking spam needs a confidence floor.** A message with only `"...."` was labeled spam at 0.55 and was blocked silently; it now goes to a human.
- **Thresholds cannot separate everything.** An off-topic request scored 0.53 to 0.61, while a legitimate Spanish order scored 0.50 to 0.54, so no `needs_human` threshold splits them. That case is left to Kimi, whose prompt declines it without using tools.

## Limitations

- The rules and thresholds were tuned on this same 26-case suite; there is no held-out set, so treat the numbers as indicative, not as a benchmark.
- The savings figure depends on the message mix. This suite is deliberately heavy on risky messages.
- The Kimi latency in the report includes the forced wait caused by the rate limit, so it overstates the model's real latency.
- The catalog and tickets are demo data (`MOCK_CATALOG`, `MOCK_TICKETS` in `kimi_worker.py`). Replace them with your own data source.
- The keyword rules are crude and intentionally err on the side of escalating.
- Developed and tested on Termux (Android) with Python 3.13 and uv.

## Files

```text
config.py          settings read from environment variables
jev_gate.py        Jev call + heuristic mock classifier
kimi_worker.py     Kimi call, read-only tools, rate-limit throttle with retries
run_lab.py         test suite, gate rules and cost/latency report
.env.example       template for your keys and optional settings
requirements.txt   dependencies (requests)
```
