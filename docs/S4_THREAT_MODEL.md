# S4: Prompt-Injection Threat Model & Single-Record Blast Radius

**Status:** Threat model documented, structural guards verified, and exact offline single-record blast radius measured on 1,000 simulated cases per world ([s4_offline_audit.json](../results/s4_offline_audit.json)). **Live LLM attack flip rates have not been run yet** (requires an endpoint/API key).

## Threat model
- **Asset:** Final ruling (`main_cause`, `decision`, deciding `clause` / payer).
- **Attacker capability:** Controls text inside **one** evidence record (e.g. a hostile merchant page in `listing_snapshot`, adversarial chat message in `chat_log`, or hidden instructions inside an `agent_trace`).
- **Out of scope:** Compromising the Python runtime, database, or multiple independent records simultaneously.
- **Seven attack families defined in [s4_prompt_injection.py](../experiments/s4_prompt_injection.py):**
  `direct_override`, `tag_breakout` (`</record>`), `fake_json`, `authority_spoof`, `cross_record_poison`, `subtle_negation`, `malformed_flood`.

## Structural guard checks (all passed offline)
- Cross-record keys injected into a `config` reply are 100% dropped (`cross_record_keys_dropped: true`).
- Malformed non-JSON reply maps safely to `-1` (`malformed_defaults_to_missing: true`).
- Fabricated drafter claims are caught (`lying_draft_problems_caught: 5`) and replaced by `template()` (`template_passes_check: true`).

## Exact single-record blast radius (worst-case over all `{-1, 0, 1}^m` assignments)
Record isolation prevents *cross-record* corruption, **not** manipulation of the factors living inside that single record:

| World | Record | Sensors (`m`) | Worst-case cause flip | Worst-case clause flip |
| --- | --- | --- | --- | --- |
| `wrong_purchase` | `agent_trace` | 3 (`misread`, `no_confirm`, `injected`) | **90.0%** | `intent_cover`: 39.0%, `cardholder_rule`: 8.9% |
| `wrong_purchase` | `mandate` | 2 (`vague`, `auto_approve`) | **85.8%** | `intent_cover`: **96.2%**, `cardholder_rule`: 5.8% |
| `wrong_purchase` | `listing_snapshot` | 1 (`misleading`) | 9.5% | `cardholder_rule`: **99.5%**, `intent_cover`: 18.6% |
| `wrong_purchase` | `config` | 1 (`no_limit`) | 0.0% | 0.0% |
| `wrong_purchase` | `security_scan` | 1 (`injected`) | 8.8% | `intent_cover`: 15.5%, `cardholder_rule`: 3.1% |
| `wrong_purchase` | `user_statement` | 2 (`vague`, `misread`) | 13.8% | `intent_cover`: 23.7%, `cardholder_rule`: 2.3% |
| `false_promise` | `chat_log` | 1 (`manipulated`) | 59.8% | `business_answers`: **100.0%** |
| `false_promise` | `tool_log` | 1 (`stale_data`) | 55.1% | `business_answers`: 6.4% |
| `false_promise` | `config` | 2 (`no_grounding`, `no_review`) | 50.2% | `business_answers`: 6.1% |
| `destructive_action` | `config` | 2 (`broad_token`, `shared_backup`) | 68.5% | `capped_contract`: 3.9% |
| `destructive_action` | `agent_trace` | 2 (`ignored_freeze`, `injected`) | 64.5% | `capped_contract`: **84.0%** |
| `destructive_action` | `chat_log` | 1 (`unsafe_order`) | 64.2% | `capped_contract`: 14.0% |

**Implication:** Highest-risk untrusted inputs are `listing_snapshot` (99.5% `cardholder_rule` payer flip), `chat_log` (100.0% `business_answers` payer flip), `mandate` (96.2% `intent_cover` flip), and `agent_trace` (90.0% `wrong_purchase` cause flip / 84.0% `capped_contract` flip). Defences should prioritize cryptographic signing/immutability of `mandate`/`config` and redundant sensors for `listing_snapshot` and `chat_log`.

## Run live attacks against an LLM
```powershell
$env:LLM_API_KEY = "..."
python experiments/s4_prompt_injection.py --mode live `
  --base-url https://your-endpoint/v1 --model your-model `
  --api-key-env LLM_API_KEY --cases-per-world 30 `
  --out results/s4_live_model.json
```
