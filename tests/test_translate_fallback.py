"""Тесты резервных бесплатных переводчиков и цепочки fallback."""

from __future__ import annotations

import json

import httpx
import pytest

from translator.translate.base import TranslationResult
from translator.translate.fallback import FallbackTranslator, TranslationUnavailableError
from translator.translate.google_free import GoogleFreeError, GoogleFreeTranslator
from translator.translate.microsoft import MicrosoftFreeError, MicrosoftFreeTranslator
from translator.translate.mymemory import MyMemoryError, MyMemoryTranslator


class _FakeResp:
    def __init__(
        self,
        status_code: int = 200,
        payload=None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeClient:
    def __init__(self, responses, post_responses=None) -> None:
        self.responses = list(responses)
        self.post_responses = list(post_responses or [])
        self.get_calls: list[dict] = []
        self.post_calls: list[dict] = []

    def get(self, url, params=None):
        self.get_calls.append({"url": url, "params": params})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def post(self, url, params=None, headers=None, json=None):
        self.post_calls.append(
            {"url": url, "params": params, "headers": headers, "json": json}
        )
        response = self.post_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class _RepeatingClient:
    def __init__(self, response) -> None:
        self.response = response
        self.calls: list[dict] = []

    def get(self, url, params=None):
        self.calls.append({"url": url, "params": params})
        return self.response


def _google_ok(translated: str, detected: str | None = None):
    payload = [[[translated, "source", None, None, 10]], None]
    if detected is not None:
        payload.append(detected)
    return _FakeResp(200, payload)


def _ms_ok(translated: str, detected: str | None = None):
    item: dict = {"translations": [{"text": translated, "to": "en"}]}
    if detected is not None:
        item["detectedLanguage"] = {"language": detected, "score": 1.0}
    return _FakeResp(200, [item])


# ---------- Google ----------


def test_google_translates_and_detects_language():
    client = _FakeClient([_google_ok("Hello, how are you?", "ru")])
    tr = GoogleFreeTranslator(client=client)

    res = tr.translate("Привет, как дела?", target_lang="en")

    assert res.text == "Hello, how are you?"
    assert res.source_lang == "ru"
    assert res.target_lang == "en"
    params = client.get_calls[0]["params"]
    assert params["client"] == "gtx"
    assert params["sl"] == "auto"
    assert params["tl"] == "en"


def test_google_maps_language_codes():
    client = _FakeClient([_google_ok("你好"), _google_ok("Привет")])
    tr = GoogleFreeTranslator(client=client)

    tr.translate("Привет", target_lang="zh", source_lang="rus")
    assert client.get_calls[0]["params"]["sl"] == "ru"
    assert client.get_calls[0]["params"]["tl"] == "zh-CN"

    tr.translate("Hello", target_lang="ru", source_lang="eng")
    assert client.get_calls[1]["params"]["sl"] == "en"
    assert client.get_calls[1]["params"]["tl"] == "ru"


def test_google_splits_long_text():
    text = " ".join(["слово"] * 200)
    client = _RepeatingClient(_google_ok("part", "ru"))
    tr = GoogleFreeTranslator(client=client)

    res = tr.translate(text, target_lang="en", source_lang="ru")

    assert len(client.calls) > 1
    assert res.text.startswith("part part")
    for call in client.calls:
        assert len(call["params"]["q"].encode("utf-8")) <= 1500


@pytest.mark.parametrize(
    "response",
    [
        _FakeResp(500, text="server error"),
        _FakeResp(200, None, text="not json"),
        _FakeResp(200, {"unexpected": True}),
        _FakeResp(200, [[["", "x", None, None, 10]], None, "ru"]),
        httpx.ConnectError("offline"),
    ],
)
def test_google_errors_raise(response):
    tr = GoogleFreeTranslator(client=_FakeClient([response]))
    with pytest.raises(GoogleFreeError):
        tr.translate("Привет", target_lang="en", source_lang="ru")


# ---------- Microsoft ----------


def test_microsoft_translates_and_caches_token():
    client = _FakeClient(
        [_FakeResp(200, text="token-1")],
        [_ms_ok("Hello", "ru"), _ms_ok("How are you?", "ru")],
    )
    tr = MicrosoftFreeTranslator(client=client)

    res = tr.translate("Привет", target_lang="en", source_lang="ru")

    assert res.text == "Hello"
    assert res.source_lang == "ru"
    call = client.post_calls[0]
    assert call["headers"]["Authorization"] == "Bearer token-1"
    assert call["params"] == {"api-version": "3.0", "to": "en", "from": "ru"}
    assert call["json"] == [{"Text": "Привет"}]

    tr.translate("Как дела?", target_lang="en", source_lang="ru")
    assert len(client.get_calls) == 1
    assert len(client.post_calls) == 2


def test_microsoft_refreshes_token_on_401():
    client = _FakeClient(
        [_FakeResp(200, text="token-1"), _FakeResp(200, text="token-2")],
        [_FakeResp(401, text="expired"), _ms_ok("Hello", "ru")],
    )
    tr = MicrosoftFreeTranslator(client=client)

    res = tr.translate("Привет", target_lang="en", source_lang="ru")

    assert res.text == "Hello"
    assert len(client.get_calls) == 2
    assert client.post_calls[1]["headers"]["Authorization"] == "Bearer token-2"


def test_microsoft_autodetect_and_zh_mapping():
    client = _FakeClient(
        [_FakeResp(200, text="token-1")],
        [_ms_ok("Привет", "zh")],
    )
    tr = MicrosoftFreeTranslator(client=client)

    res = tr.translate("Hello", target_lang="zh")

    assert res.text == "Привет"
    assert res.source_lang == "zh"
    params = client.post_calls[0]["params"]
    assert params["to"] == "zh-Hans"
    assert "from" not in params


@pytest.mark.parametrize(
    "get_response,post_responses",
    [
        (_FakeResp(500, text="auth failed"), []),
        (_FakeResp(200, text=""), []),
        (
            _FakeResp(200, text="token-1"),
            [_FakeResp(500, text="translate failed")],
        ),
        (
            _FakeResp(200, text="token-1"),
            [_FakeResp(200, {"bad": "shape"})],
        ),
        (
            httpx.ConnectError("offline"),
            [],
        ),
    ],
)
def test_microsoft_errors_raise(get_response, post_responses):
    client = _FakeClient([get_response], post_responses)
    tr = MicrosoftFreeTranslator(client=client)
    with pytest.raises(MicrosoftFreeError):
        tr.translate("Привет", target_lang="en", source_lang="ru")


# ---------- Fallback ----------


class _Provider:
    def __init__(self, name, result=None, error=None):
        self.name = name
        self.result = result
        self.error = error
        self.calls: list[tuple] = []

    def translate(self, text, target_lang, source_lang=None):
        self.calls.append((text, target_lang, source_lang))
        if self.error is not None:
            raise self.error
        return self.result


def test_fallback_uses_next_provider_and_caches_result():
    first = _Provider("mymemory", error=RuntimeError("quota exhausted"))
    second = _Provider("google", result=TranslationResult("Hello", "ru", "en"))
    chain = FallbackTranslator([first, second])

    res = chain.translate("Привет", target_lang="en", source_lang="ru")

    assert res.text == "Hello"
    assert len(first.calls) == 1
    assert len(second.calls) == 1

    again = chain.translate("Привет", target_lang="en", source_lang="ru")
    assert again.text == "Hello"
    assert len(first.calls) == 1
    assert len(second.calls) == 1


def test_fallback_skips_providers_without_autodetect():
    no_auto = _Provider(
        "mymemory",
        result=TranslationResult("wrong", None, "en"),
    )
    no_auto.supports_autodetect = False
    google = _Provider("google", result=TranslationResult("Hello", "ru", "en"))
    chain = FallbackTranslator([no_auto, google])

    res = chain.translate("Привет", target_lang="en", source_lang=None)

    assert res.text == "Hello"
    assert no_auto.calls == []
    assert len(google.calls) == 1


def test_fallback_skips_empty_translation():
    empty = _Provider("mymemory", result=TranslationResult("   ", "ru", "en"))
    good = _Provider("google", result=TranslationResult("Hello", "ru", "en"))
    chain = FallbackTranslator([empty, good])

    assert chain.translate("Привет", target_lang="en", source_lang="ru").text == "Hello"
    assert len(good.calls) == 1


def test_fallback_all_failed_raises_with_details():
    first = _Provider("mymemory", error=RuntimeError("quota exhausted"))
    second = _Provider("google", error=RuntimeError("blocked"))
    chain = FallbackTranslator([first, second])

    with pytest.raises(TranslationUnavailableError) as exc_info:
        chain.translate("Привет", target_lang="en", source_lang="ru")

    errors = getattr(exc_info.value, "errors", [])
    assert any("mymemory" in e for e in errors)
    assert any("google" in e for e in errors)


def test_fallback_requires_translators_and_valid_input():
    with pytest.raises(ValueError):
        FallbackTranslator([])

    chain = FallbackTranslator([_Provider("x", result=TranslationResult("ok", "ru", "en"))])
    with pytest.raises(ValueError):
        chain.translate("   ", target_lang="en")
    with pytest.raises(ValueError):
        chain.translate("Привет", target_lang="")


def test_fallback_recovers_from_mymemory_429_quota_error():
    """Регрессия к ошибке «MyMemory вернул 429 ... USED ALL AVAILABLE...»."""
    quota_body = json.dumps(
        {
            "responseData": {
                "translatedText": (
                    "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."
                )
            },
            "responseStatus": 429,
        }
    )
    mymemory_client = _FakeClient([_FakeResp(429, text=quota_body)])
    google_client = _FakeClient([_google_ok("Hello", "ru")])

    chain = FallbackTranslator(
        [
            MyMemoryTranslator(client=mymemory_client),
            GoogleFreeTranslator(client=google_client),
        ]
    )

    res = chain.translate("Привет", target_lang="en", source_lang="ru")

    assert res.text == "Hello"
    assert len(mymemory_client.get_calls) == 1
    assert len(google_client.get_calls) == 1


def test_mymemory_garbled_question_marks_is_error():
    resp = _FakeResp(
        200,
        {
            "responseStatus": 200,
            "quotaFinished": False,
            "responseData": {"translatedText": "??????, ??? ?????"},
        },
    )
    tr = MyMemoryTranslator(client=_FakeClient([resp]))
    with pytest.raises(MyMemoryError, match="повреждённый"):
        tr.translate("Привет, как дела?", target_lang="en", source_lang="ru")


def test_mymemory_429_reports_quota_message():
    body = json.dumps(
        {
            "responseData": {
                "translatedText": (
                    "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."
                )
            },
            "responseStatus": 429,
        }
    )
    tr = MyMemoryTranslator(client=_FakeClient([_FakeResp(429, text=body)]))
    with pytest.raises(MyMemoryError, match="лимит"):
        tr.translate("Привет", target_lang="en", source_lang="ru")
