"""Minimal stdlib client for OpenAI-compatible chat completion endpoints."""
import json
import time
import urllib.error
import urllib.request

_RETRY_DELAYS = (1, 2, 4)


def make_llm(base_url: str, model: str, api_key: str, timeout: float = 60.0):
    """Return a `prompt -> text` callable with temperature 0 and 1/2/4s retries on 429/5xx."""
    url = f"{base_url.rstrip('/')}/chat/completions"

    def call(prompt: str) -> str:
        body = json.dumps({
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        for attempt in range(len(_RETRY_DELAYS) + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as err:
                retryable = err.code == 429 or 500 <= err.code <= 599
                if not retryable or attempt == len(_RETRY_DELAYS):
                    raise
                err.close()
                time.sleep(_RETRY_DELAYS[attempt])

        raise RuntimeError("unreachable")

    return call
