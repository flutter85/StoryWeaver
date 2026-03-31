import json
import os
from pathlib import Path
from urllib import error, request


def load_local_env_file(env_path=None):
    """Load key-value pairs from a local .env file without extra dependencies."""

    resolved_path = Path(env_path or ".env")
    if not resolved_path.exists():
        return

    for raw_line in resolved_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        if key and key not in os.environ:
            os.environ[key] = value


class CloudLLMClient:
    """Minimal OpenAI-compatible chat client for cloud API calls."""

    def __init__(self):
        load_local_env_file()
        self.api_key = os.getenv("STORYWEAVER_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = (
            os.getenv("STORYWEAVER_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")

    def is_configured(self):
        return bool(self.api_key)

    def require_configuration(self):
        if not self.is_configured():
            raise RuntimeError(
                "Cloud API is not configured. Set STORYWEAVER_API_KEY "
                "or OPENAI_API_KEY first."
            )

    def chat_completion(self, model, messages, temperature=0.2, max_tokens=256):
        self.require_configuration()

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        req = request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=60) as response:
                body = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Cloud API request failed: HTTP {exc.code} {detail}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Unable to reach the cloud API: {exc.reason}") from exc

        try:
            return body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected cloud API response format: {body}") from exc