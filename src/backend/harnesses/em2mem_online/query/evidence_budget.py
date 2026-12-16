"""Allocate optional evidence details after temporal constraints are resolved."""
import re

from config_values import env_bool, env_int


def evidence_budget(question, constraints, *, query_type, event_count, window_count,
                    image_limit, current=False, followup=False):
    tokens = max(256, env_int("EM2MEM_PROMPT_EVIDENCE_TOKENS", 6000))
    full = {"mode": "full", "images": image_limit, "tokens": tokens}
    # Never drop coverage for multiple phases, explicit intervals or ongoing actions.
    if (not env_bool("EM2MEM_ADAPTIVE_EVIDENCE", True) or not event_count or current or followup
            or window_count or constraints.get("time_explicit") or constraints.get("summary")
            or constraints.get("temporal_preference") or any((constraints.get("requirements") or {}).values())
            or query_type not in {"general_qa", "visual_attribute", "entity_tracking"}
            or re.search(r"先|后|分别|变化|经过|过程|一直|每次|几次|何时|什么时候|比较|同时|顺序|详细|为什么|证据|"
                         r"\b(?:before|after|first|last|when|compare|both|change|sequence|explain|evidence|why)\b", question, re.I)
            or len(re.findall(r"[?？]", question)) > 1):
        return full
    # Preserve all text synopses and limit additional inspection images for direct facts.
    if not re.search(r"叫什么|名称|什么颜色|在哪里|在哪儿|哪种|哪一个|是谁|"
                     r"\b(?:what (?:color|colour|name)|where (?:is|was)|who (?:is|was))\b", question, re.I):
        return full
    return {"mode": "fact", "images": min(image_limit, event_count + 1, 4),
            "tokens": min(tokens, 1200 + 600 * event_count, 3600)}
