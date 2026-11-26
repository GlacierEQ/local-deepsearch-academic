from __future__ import annotations

from typing import Any, List, Optional
from urllib.parse import urlparse

import requests

from academic_deepsearch.models import DEFAULT_API_KEY, ResearchConfig


def server_root(base_url: str) -> str:
    """Strip a trailing `/v1` so `/health` can be resolved against llama-server."""
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[: -len("/v1")]
    return cleaned or base_url


def chat_model_kwargs(config: ResearchConfig, model_name: Optional[str] = None) -> dict[str, Any]:
    return {
        "model": model_name or config.chat_model,
        "base_url": config.llm_base_url,
        "api_key": config.api_key or DEFAULT_API_KEY,
        "temperature": 0.3,
    }


def embeddings_kwargs(config: ResearchConfig) -> dict[str, Any]:
    return {
        "model": config.embedding_model,
        "base_url": config.resolved_embed_url(),
        "api_key": config.api_key or DEFAULT_API_KEY,
        "check_embedding_ctx_length": False,
    }


def create_chat_model(config: ResearchConfig, model_name: Optional[str] = None):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(**chat_model_kwargs(config, model_name=model_name))


def create_embeddings(config: ResearchConfig):
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(**embeddings_kwargs(config))


def list_models(
    base_url: str,
    api_key: str = DEFAULT_API_KEY,
    timeout: float = 5.0,
    session: Optional[requests.Session] = None,
) -> List[str]:
    url = f"{base_url.rstrip('/')}/models"
    http = session or requests
    try:
        response = http.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", []) if isinstance(payload, dict) else []
        models: List[str] = []
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
        return models
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return []


def health_check(
    base_url: str,
    timeout: float = 3.0,
    session: Optional[requests.Session] = None,
) -> bool:
    url = f"{server_root(base_url)}/health"
    http = session or requests
    try:
        response = http.get(url, timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def llm_text(response: Any) -> str:
    content = getattr(response, "content", response)
    return str(content) if content is not None else ""


def validate_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
