from academic_deepsearch.llm import (
    chat_model_kwargs,
    embeddings_kwargs,
    health_check,
    list_models,
    llm_text,
    server_root,
    validate_http_url,
)
from academic_deepsearch.models import ResearchConfig


class _Resp:
    def __init__(self, status=200, payload=None, raise_http=False):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self._raise_http = raise_http

    def raise_for_status(self):
        if self._raise_http:
            import requests

            raise requests.HTTPError("bad")

    def json(self):
        return self._payload


class _Session:
    def __init__(self, resp=None, error=None):
        self.resp = resp
        self.error = error
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        if self.error:
            raise self.error
        return self.resp


def test_server_root_strips_v1():
    assert server_root("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080"
    assert server_root("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080"


def test_chat_and_embed_kwargs():
    cfg = ResearchConfig(
        llm_base_url="http://127.0.0.1:8080/v1",
        embed_base_url="http://127.0.0.1:8081/v1",
        api_key="sk-test",
        chat_model="chat",
        embedding_model="emb",
    )
    chat = chat_model_kwargs(cfg)
    assert chat["base_url"] == "http://127.0.0.1:8080/v1"
    assert chat["model"] == "chat"
    assert chat["api_key"] == "sk-test"
    assert chat["temperature"] == 0.3
    emb = embeddings_kwargs(cfg)
    assert emb["base_url"] == "http://127.0.0.1:8081/v1"
    assert emb["check_embedding_ctx_length"] is False


def test_list_models_parses_openai_payload():
    session = _Session(_Resp(payload={"data": [{"id": "model-a"}, {"id": "model-b"}, {"nope": 1}]}))
    models = list_models("http://127.0.0.1:8080/v1", session=session)
    assert models == ["model-a", "model-b"]
    assert session.calls[0]["url"].endswith("/v1/models")


def test_list_models_errors_return_empty():
    import requests

    assert list_models("http://x", session=_Session(error=requests.ConnectionError())) == []
    assert list_models("http://x", session=_Session(_Resp(raise_http=True))) == []


def test_health_check():
    import requests

    assert health_check("http://127.0.0.1:8080/v1", session=_Session(_Resp(200)))
    assert not health_check("http://127.0.0.1:8080/v1", session=_Session(_Resp(503)))
    assert not health_check("http://127.0.0.1:8080/v1", session=_Session(error=requests.Timeout()))


def test_llm_text_and_url_validation():
    class Msg:
        content = "hi"

    assert llm_text(Msg()) == "hi"
    assert llm_text("plain") == "plain"
    assert validate_http_url("http://127.0.0.1:8080/v1")
    assert not validate_http_url("not-a-url")
