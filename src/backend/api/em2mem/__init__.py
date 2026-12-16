"""Original Web and Rokid wire protocol, grouped by endpoint responsibility."""
from services.em2mem import common, answering, schemas, streaming
from .app_setup import app
from . import runtime_api, memories, questions, sessions, uploads, controls

app.include_router(runtime_api.router)
app.include_router(memories.router)
app.include_router(questions.router)
app.include_router(sessions.router)
app.include_router(uploads.router)
app.include_router(controls.router)
