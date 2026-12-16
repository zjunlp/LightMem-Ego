"""Model selection by role. Explicit session credentials never enter worker defaults."""
from config_values import first_value
from harnesses.em2mem_online.model_context import model_name

DEFAULT_MODEL = "gpt-5.4"
_RESPONSE = ("EM2MEM_QUERY_RESPOND_MODEL", "EM2MEM_RESPOND_MODEL")
_MEMORY = ("EM2MEM_MEMORY_MODEL", "OPENAI_MODEL")
_ROLES = {
    "memory": _MEMORY,
    "episodic": ("EM2MEM_MST_EPISODIC_MODEL", *_MEMORY),
    "refine": ("EM2MEM_MST_REFINE_MODEL", "EM2MEM_VLM_MODEL", "OPENAI_MODEL"),
    "external": ("EM2MEM_EXTERNAL_OPENAI_MODEL", "EM2MEM_MST_REFINE_MODEL", "OPENAI_MODEL"),
    "response": (*_RESPONSE, "OPENAI_MODEL"),
    "retriever": ("EM2MEM_QUERY_RETRIEVER_MODEL", "EM2MEM_QUERY_LLM_MODEL", "OPENAI_MODEL"),
    "long_term": (*_RESPONSE, "EM2MEM_QUERY_LLM_MODEL", "OPENAI_MODEL"),
    "short_term": ("EM2MEM_MST_ANSWER_MODEL", *_RESPONSE, "OPENAI_MODEL"),
    "current": ("EM2MEM_MCUR_ANSWER_MODEL", "EM2MEM_MST_ANSWER_MODEL", *_RESPONSE, "OPENAI_MODEL"),
}


def worker_model(role: str, default: str | None = None) -> str | None:
    return first_value(*_ROLES[role], default=default)


def query_model_for(role: str) -> str:
    return model_name() or worker_model(role, DEFAULT_MODEL)


def memory_llm(model_name: str, retries: int):
    """An explicit provider uses the deployed model ID and avoids the legacy response cache."""
    from em2mem.llm import LLMModel

    provider = first_value("EM2MEM_MEMORY_PROVIDER")
    options = {"provider": provider, "session_scoped": True} if provider == "openai" else {}
    return LLMModel(model_name=model_name, max_retries=retries, **options)
