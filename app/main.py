from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api.actions import router as actions_router
from app.api.admin import router as admin_router
from app.api.agent import router as agent_router
from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.extract import router as extract_router
from app.api.feedback import router as feedback_router
from app.api.jobs import router as jobs_router
from app.api.observability import router as observability_router
from app.api.kb import router as kb_router
from app.api.rageval import router as rageval_router
from app.api.review import router as review_router
from app.graph import runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.tools import registry as tool_registry
    tool_registry.scan_builtin()
    await runtime.init_graph()
    yield
    await runtime.close_graph()


app = FastAPI(title="知行客服", version="0.1.0", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(conversations_router)
app.include_router(agent_router)
app.include_router(extract_router)
app.include_router(kb_router)
app.include_router(jobs_router)
app.include_router(admin_router)
app.include_router(rageval_router)
app.include_router(actions_router)
app.include_router(feedback_router)
app.include_router(review_router)
app.include_router(observability_router)

app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/", include_in_schema=False)
async def index() -> RedirectResponse:
    return RedirectResponse("/static/index.html")


@app.get("/kb", include_in_schema=False)
async def kb_page() -> RedirectResponse:
    return RedirectResponse("/static/kb.html")


@app.get("/admin", include_in_schema=False)
async def admin_page() -> RedirectResponse:
    return RedirectResponse("/static/admin.html")


@app.get("/rag-eval", include_in_schema=False)
async def rageval_page() -> RedirectResponse:
    return RedirectResponse("/static/rageval.html")


@app.get("/review", include_in_schema=False)
async def review_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static/review.html")


@app.get("/observability", include_in_schema=False)
async def observability_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static/observability.html")
