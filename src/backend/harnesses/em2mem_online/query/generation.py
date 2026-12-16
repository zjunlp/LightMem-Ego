"""Model retries and timing for streamed and synchronous answers."""
import time
from typing import Any

from .generation_errors import GenerationCallError, exception_chain, safe_error_text
from .timing import _eval_duration_ms, _eval_utc_now_iso, _ms


def _model_last_debug(model: Any) -> dict[str, Any]:
    debug = getattr(model, "last_debug", None)
    if isinstance(debug, dict) and debug:
        return dict(debug)
    inner = getattr(model, "model", None)
    debug = getattr(inner, "last_debug", None)
    return dict(debug) if isinstance(debug, dict) else {}


def _llm_generate_with_retries(model: Any, prompt: Any, attempts: int) -> tuple[str, dict[str, Any]]:
    attempts = max(1, int(attempts or 1))
    errors: list[str] = []
    last_debug: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    last_error = None
    for attempt in range(1, attempts + 1):
        call_started_at = _eval_utc_now_iso()
        call_start = time.perf_counter()
        try:
            answer = str(model.generate(prompt)).strip()
            last_debug = _model_last_debug(model)
            if answer:
                return answer, {
                    "attempts": attempt,
                    "attempt_errors": errors,
                    "last_debug": last_debug,
                    "llm_call_started_at": call_started_at,
                    "llm_call_finished_at": _eval_utc_now_iso(),
                    "llm_call_duration_ms": _eval_duration_ms(call_start),
                }
            raise RuntimeError("empty answer from LLM")
        except Exception as exc:
            last_error = exc
            last_debug = _model_last_debug(model)
            errors.append(f"attempt {attempt}/{attempts}: {type(exc).__name__}: {safe_error_text(exc)}")
            failures.append({"attempt": attempt, "started_at": call_started_at,
                             "duration_ms": _eval_duration_ms(call_start),
                             "error_chain": exception_chain(exc), "last_debug": last_debug})
            if attempt < attempts:
                time.sleep(min(2.0, 0.25 * attempt))
    raise GenerationCallError("; ".join(errors) or "LLM generation failed", {"attempts": failures}) from last_error


def _llm_stream_with_retries(
    model: Any,
    prompt: Any,
    attempts: int,
    on_chunk: Any = None,
) -> tuple[str, dict[str, Any]]:
    attempts = max(1, int(attempts or 1))
    errors: list[str] = []
    last_debug: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    last_error = None
    for attempt in range(1, attempts + 1):
        call_started_at = _eval_utc_now_iso()
        call_start = time.perf_counter()
        try:
            if attempt > 1 and callable(getattr(on_chunk, "reset", None)):
                on_chunk.reset()
            stream_fn = getattr(model, "stream_generate", None)
            if callable(stream_fn):
                answer = str(stream_fn(prompt, on_chunk=on_chunk)).strip()
            else:
                answer = str(model.generate(prompt)).strip()
            last_debug = _model_last_debug(model)
            if answer:
                return answer, {
                    "attempts": attempt,
                    "attempt_errors": errors,
                    "last_debug": last_debug,
                    "llm_call_started_at": call_started_at,
                    "llm_call_finished_at": _eval_utc_now_iso(),
                    "llm_call_duration_ms": _eval_duration_ms(call_start),
                }
            raise RuntimeError("empty answer from LLM")
        except Exception as exc:
            last_error = exc
            last_debug = _model_last_debug(model)
            errors.append(f"attempt {attempt}/{attempts}: {type(exc).__name__}: {safe_error_text(exc)}")
            failures.append({"attempt": attempt, "started_at": call_started_at,
                             "duration_ms": _eval_duration_ms(call_start),
                             "error_chain": exception_chain(exc), "last_debug": last_debug})
            if attempt < attempts:
                time.sleep(min(2.0, 0.25 * attempt))
    raise GenerationCallError("; ".join(errors) or "LLM generation failed", {"attempts": failures}) from last_error


def _make_timed_chunk_handler(
    stream_handler: Any,
    stage: str = "answer",
) -> tuple[Any, dict[str, Any]]:
    timing: dict[str, Any] = {
        "stream_first_token_ms": None,
        "stream_first_token_at": None,
        "stream_chunk_count": 0,
        "stream_text_chars": 0,
    }
    started_at = time.perf_counter()

    def _on_chunk(text: Any) -> None:
        chunk = str(text or "")
        if not chunk:
            return
        timing["stream_chunk_count"] = int(timing.get("stream_chunk_count") or 0) + 1
        timing["stream_text_chars"] = int(timing.get("stream_text_chars") or 0) + len(chunk)
        elapsed_ms = _ms(started_at)
        event = {
            "type": "delta",
            "stage": stage,
            "delta": chunk,
            "server_generation_elapsed_ms": elapsed_ms,
        }
        if timing.get("stream_first_token_ms") is None and chunk.strip():
            timing["stream_first_token_ms"] = elapsed_ms
            timing["stream_first_token_at"] = _eval_utc_now_iso()
            event["first_token"] = True
        _emit_stream_event(stream_handler, event)

    def reset():
        timing.update(stream_first_token_ms=None, stream_first_token_at=None,
                      stream_chunk_count=0, stream_text_chars=0)
        _emit_stream_event(stream_handler, {"type": "progress", "stage": "retry", "reset_answer": True})

    _on_chunk.reset = reset
    return _on_chunk, timing


def _extract_stream_timing(debug: Any) -> dict[str, Any]:
    if not isinstance(debug, dict):
        return {}
    candidates: list[Any] = [debug.get("stream_timing")]
    for key in (
        "primary_generation",
        "fallback_text_only_debug",
        "text_only_fallback_debug",
        "llm_debug",
        "last_debug",
    ):
        nested = debug.get(key)
        if isinstance(nested, dict):
            candidates.append(nested.get("stream_timing"))
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("stream_first_token_ms") is not None:
            return candidate
    return {}


def _attach_stream_latency(latency: dict[str, Any], *debug_values: Any) -> None:
    for value in debug_values:
        timing = _extract_stream_timing(value)
        if not timing:
            continue
        latency["stream_model_first_token_ms"] = timing.get("stream_first_token_ms")
        latency["stream_model_first_token_at"] = timing.get("stream_first_token_at")
        latency["stream_chunk_count"] = timing.get("stream_chunk_count")
        latency["stream_text_chars"] = timing.get("stream_text_chars")
        return


def _emit_stream_event(stream_handler: Any, event: dict[str, Any]) -> None:
    if not callable(stream_handler):
        return
    try:
        if event.get("type") == "final":
            raw = event.get("raw") or {}
            debug = raw.get("llm_debug") or raw.get("answer_debug") or {}
            if (event.get("generation_status") == "local_evidence_summary"
                    or debug.get("local_fallback_used")
                    or (debug.get("fallback_used") and debug.get("error_debug"))):
                event = {"type": "error", "status": "failed", "stage": "answer",
                         "message": "回答生成失败，未获得有效的模型答案。"}
        stream_handler(event)
    except Exception:
        pass
