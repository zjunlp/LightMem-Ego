"""Classify time scope, summary, status and visual questions before retrieval."""
from __future__ import annotations

import re
from typing import Any

from config_values import env_bool as _env_bool
from harnesses.em2mem_online.reasoning.query_constraints import parse_query_constraints

from .query_router import QueryRouter


def _contains_keyword(text: str, keyword: str) -> bool:
    lower = (text or "").lower()
    needle = str(keyword or "").strip().lower()
    if not needle:
        return False
    if needle.isascii():
        prefix = r"(?<![a-z0-9])" if needle[0].isalnum() else ""
        suffix = r"(?![a-z0-9])" if needle[-1].isalnum() else ""
        return re.search(prefix + re.escape(needle) + suffix, lower) is not None
    return needle in lower


def _contains_keyword_any(text: str, keywords: Any) -> bool:
    return any(_contains_keyword(text, keyword) for keyword in keywords)


def _current_fast_path_enabled() -> bool:
    return _env_bool("EM2MEM_CURRENT_FAST_PATH_ENABLED", True)


def _is_current_fast_question(question: str) -> bool:
    q = (question or "").strip().lower()
    if not q:
        return False
    constraints = parse_query_constraints(question)
    if constraints.get("requires_history") or constraints.get("summary"):
        return False
    if constraints.get("requires_current"):
        return True
    if _is_non_current_history_scope_question(q):
        return False
    return _contains_keyword_any(q, _EXPLICIT_CURRENT_FAST_KEYWORDS)


def _wants_current_fast_path(
    question: str,
    *,
    retrieval_mode: str = "auto",
    memory_mode: str = "auto",
    use_current: bool | None = None,
    use_short_term: bool | None = None,
    use_long_term: bool | None = None,
) -> bool:
    if _is_span_count_question(question):
        return False
    if not _current_fast_path_enabled() or use_current is False:
        return False
    retrieval = str(retrieval_mode or "auto").strip().lower()
    memory = str(memory_mode or "auto").strip().lower()
    if retrieval == "current" or memory == "current":
        return True
    if use_current is True and use_short_term is False and use_long_term is False:
        return True
    return _is_current_fast_question(question)


_VISUAL_EVENT_KEYWORDS = (
    "现在", "当前", "此刻", "正在", "画面", "看见", "看到", "出现", "东西", "物体", "场景",
    "刚才", "刚刚", "最近", "上一段", "发生了什么", "做什么", "有什么",
    "这是什么", "这个是什么", "这是啥", "这是什么东西", "看到什么", "看到了什么", "能看到什么", "当前场景",
    "what is in", "what's in", "what happened", "what just happened", "recently", "just now",
    "a moment ago", "a few seconds ago", "now", "currently", "right now", "at this moment",
    "current frame", "current scene", "current view", "current screen", "in the current frame",
    "in the current scene", "in front of me", "visible", "object", "thing", "scene", "frame",
    "screen", "display", "on screen", "on the screen", "what do you see", "what can you see",
    "what is visible", "what can be seen", "what is shown", "what is on screen",
    "what's on screen", "what is on the screen", "what's on the screen", "what am i seeing",
    "what am i looking at", "describe the scene", "describe current scene",
    "describe the current scene", "read the screen", "read the current screen", "text on screen",
    "what is this?", "what's this?", "what is that?", "what's that?",
)


_SUMMARY_KEYWORDS = (
    "总结", "概括", "到目前为止", "整个", "全程", "主要发生",
    "summary", "summarize", "recap", "overall", "overview", "brief summary",
    "briefly summarize", "main content", "main points", "what has happened so far",
    "what happened so far", "what is this video about", "what is going on in the video",
    "describe the video", "describe what happened", "entire video", "whole video",
)


_MEMORY_STATUS_KEYWORDS = (
    "检索库", "记忆库", "多少记忆", "构建了多少", "ready", "准备好", "长期记忆", "短期记忆",
    "m_cur", "m_st", "m_lt", "memory status", "memory ready", "index ready", "component version",
)


_COUNT_QUERY_KEYWORDS = (
    "一共", "总共", "总计", "总共有", "一共有", "多少", "几个", "几次", "几幅", "几张", "数量",
    "count", "how many", "total", "in total", "altogether",
)


_SPAN_QUERY_KEYWORDS = (
    "从刚才到现在", "从刚刚到现在", "刚才到现在", "刚刚到现在", "到现在", "到目前为止",
    "since just now", "from just now", "so far", "up to now",
)


_CURRENT_SURFACE_KEYWORDS = (
    "当前画面", "现在画面", "此刻画面", "画面里现在", "当前场景", "当前帧", "眼前",
    "current frame", "in the current frame", "current scene", "current view", "current screen",
    "current image", "in the current scene", "in the current view", "in front of me",
)


_EXPLICIT_CURRENT_FAST_KEYWORDS = _CURRENT_SURFACE_KEYWORDS + (
    "此刻", "正在", "正在发生", "正在做", "现在在做", "现在发生", "眼下", "实时",
    "这是什么", "这个是什么", "这是啥", "这是什么东西", "看到什么", "看到了什么", "能看到什么",
    "right now", "at this moment", "what is happening now", "what's happening now",
    "what is going on now", "what's going on now", "what do you see", "what can you see",
    "what am i seeing", "what am i looking at", "what is on screen", "what's on screen",
    "what is on the screen", "what's on the screen", "what is visible now",
    "what can you see now", "describe current scene", "describe the current scene",
    "read the current screen", "what is this?", "what's this?", "what is that?", "what's that?",
)


_HISTORY_SCOPE_FAST_PATH_BLOCK_KEYWORDS = (
    "刚才", "刚刚", "最近", "上一段", "前面一点", "刚发生", "不久前", "前一会", "前面",
    "之前", "以前", "过去", "从开始", "从头", "从头到尾", "全过程", "整个视频", "全程",
    "到现在", "到目前", "到目前为止", "目前为止", "出现过", "有哪些", "哪些", "列出",
    "总结", "概括", "整体", "主要发生", "发生了什么",
    "just now", "recently", "earlier", "previously", "last segment", "last scene",
    "before", "after", "so far", "up to now", "from the beginning", "entire video",
    "whole video", "summary", "summarize", "recap", "overall", "overview", "what happened",
    "what happened so far", "what has happened so far",
)


def _is_visual_event_question(question: str, query_type: str | None = None) -> bool:
    text = str(question or "").lower()
    if str(query_type or "") in {"current_perception", "recent_recall"}:
        return True
    return _contains_keyword_any(text, _VISUAL_EVENT_KEYWORDS)


def _is_summary_question_text(question: str, query_type: str | None = None) -> bool:
    text = str(question or "").lower()
    return str(query_type or "") in {"long_term_summary"} or _contains_keyword_any(text, _SUMMARY_KEYWORDS)


def _is_memory_status_question(question: str) -> bool:
    text = str(question or "").lower()
    return _contains_keyword_any(text, _MEMORY_STATUS_KEYWORDS)


def _is_span_count_question(question: str) -> bool:
    text = str(question or "").lower()
    if not _contains_keyword_any(text, _COUNT_QUERY_KEYWORDS):
        return False
    has_span = _contains_keyword_any(text, _SPAN_QUERY_KEYWORDS)
    has_recent = _contains_keyword_any(text, QueryRouter.RECENT_KWS)
    has_current = _contains_keyword_any(text, QueryRouter.CURRENT_KWS)
    return bool(has_span or (has_recent and has_current))


def _is_non_current_history_scope_question(question: str) -> bool:
    text = str(question or "").lower()
    if parse_query_constraints(question).get("time_explicit"):
        return True
    if _is_span_count_question(text):
        return True
    if _contains_keyword_any(text, _HISTORY_SCOPE_FAST_PATH_BLOCK_KEYWORDS):
        return True
    has_aggregate = _contains_keyword_any(text, _COUNT_QUERY_KEYWORDS) or _contains_keyword_any(text, ["所有", "全部", "有哪些", "which", "list"])
    has_current_surface = _contains_keyword_any(text, _CURRENT_SURFACE_KEYWORDS)
    return bool(has_aggregate and not has_current_surface)
