from typing import Any
from typing import Optional
from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    mode: Optional[str] = None
    response_mode: str = "legacy"
    retrieval_mode: str = "auto"
    use_image_evidence: Any = "auto"
    max_image_frames: int = 3
    max_image_evidence: Optional[int] = 9
    text_top_k: Optional[int] = None
    visual_top_k: Optional[int] = None
    final_evidence_k: Optional[int] = None
    memory_mode: str = "auto"
    use_current: Optional[bool] = None
    use_short_term: Optional[bool] = None
    use_long_term: Optional[bool] = None
    use_interaction_cache: bool = True
    cache_mode: str = "auto"
    debug_router: bool = False
    long_term_retrieval_scheme: Optional[str] = None
    retrieval_scheme: Optional[str] = None
    client_source: str = "unknown"
    input_method: str = "unknown"
    answer_tts: bool = False


class QaHistoryAppendRequest(BaseModel):
    question: str
    answer: str = ""
    client_source: str = "unknown"
    input_method: str = "unknown"
    status: str = "done"
    error: str = ""
    metadata: Optional[dict[str, Any]] = None


class ClearShortTermRequest(BaseModel):
    clear_archive: bool = False


class RefineShortTermRequest(BaseModel):
    backend: str = "mock"
    limit_events: int = 5
    event_id: Optional[str] = None
    force_refine: bool = False


class ConsolidateShortTermRequest(BaseModel):
    backend: str = "openai"
    update_em2mem: bool = True
    force: bool = False
    limit_windows: Optional[int] = None


class BuildCurrentFromStreamRequest(BaseModel):
    force: bool = False
    limit_chunks: Optional[int] = None


class AppendMemoryIncrementalRequest(BaseModel):
    episode_ids: Optional[list[str]] = None
    append_ready_episodes: bool = True
    force: bool = False
    skip_graph_semantic: bool = False


class StreamStartRequest(BaseModel):
    session_id: Optional[str] = None
    run_id: Optional[str] = None
    input_mode: Optional[str] = None
    chunk_duration: float = 5.0
    metadata: Optional[dict[str, Any]] = None
    owner_id: Optional[str] = None
    device_id: Optional[str] = None
    device_type: Optional[str] = None


class StreamEndRequest(BaseModel):
    final_chunk_index: Optional[int] = None
    close_open_event: bool = True
    force_accept: bool = False


class StreamRetryChunkRequest(BaseModel):
    chunk_index: int
    force: bool = False
