# S1: LLM Reader Evaluation

**Status:** Harness built and pipeline self-tested (`mock_self_test` only). **Zero live LLM calls have been run yet** because no API endpoint/key was provided in this session.

## Files
- Runner: [s1_llm_reader.py](../experiments/s1_llm_reader.py)
- Client: [llm_client.py](../mandatecourt/junior/llm_client.py)
- Synthetic texts: [case_text.py](../mandatecourt/junior/case_text.py)
- Mock self-test output (NOT an LLM result): [s1_mock_selftest.json](../results/s1_mock_selftest.json)

## How to run on one open and one commercial model
API keys are read **only** from an environment variable name passed via `--api-key-env` (never logged, printed, or written to disk).

```powershell
# Example: open model via any OpenAI-compatible endpoint (e.g. Ollama / vLLM / Groq)
$env:OPEN_LLM_KEY = "..."
python experiments/s1_llm_reader.py `
  --base-url https://your-open-endpoint/v1 `
  --model your-open-model `
  --api-key-env OPEN_LLM_KEY `
  --cases-per-world 50 `
  --out results/s1_open.json

# Example: commercial model
$env:COMMERCIAL_LLM_KEY = "..."
python experiments/s1_llm_reader.py `
  --base-url https://your-commercial-endpoint/v1 `
  --model your-commercial-model `
  --api-key-env COMMERCIAL_LLM_KEY `
  --cases-per-world 50 `
  --out results/s1_commercial.json
```

## Metrics recorded
- `observed_signal_accuracy`: fraction of non-missing sensors extracted accurately
- `observed_missed_to_neg1_rate`: malformed / unparsed answers safely mapped to `-1`
- `ruling_accuracy_oracle_signals` vs `ruling_accuracy_extracted_signals` (`ruling_drop_pts`)
- `cause_agreement_with_oracle`, `abstain_rate_oracle`, `abstain_rate_extracted`
- Per-sensor confusion counts (`tp`, `tn`, `fp`, `fn`, `missed_to_neg1`, `false_fill`)
- `mean_latency_s` per `read_record` call

## Mock pipeline self-test (NOT a real LLM result)
With `--dry-run-mock oracle` (20 cases per world, seed 0), all 3 worlds verified `observed_signal_accuracy = 1.0`, `ruling_drop_pts = 0.0`, `cause_agreement_with_oracle = 1.0`. This confirms wiring and metrics only.
