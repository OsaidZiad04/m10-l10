"""FastAPI application — recipe service.

This module wires the path operations, lifespan, CORS middleware, and
the Stretch Tue authentication layer.
"""
import importlib
import os
from contextlib import asynccontextmanager

import spacy
import weaviate
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from neo4j import GraphDatabase
from passlib.context import CryptContext
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from transformers import pipeline

from .auth import create_access_token, require_admin_jwt, require_api_key_or_jwt
from .deps import get_embedder, get_generator, get_nlp, get_session, get_weaviate
from .kg import UnsupportedQueryError, wrap_kg_query
from .models import (
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    KGRequest,
    KGResponse,
    RAGRequest,
    RAGResponse,
    ReadyDetail,
    UnsupportedQueryDetail,
)
from .nlp import extract_entities
from .rag import compose_rag


SUPPORTED_PATTERNS = [
    "recipes using an ingredient",
    "recipes by an author",
    "recipes from a cuisine",
    "recipes from a cuisine hierarchy",
    "recipes from a cuisine using an ingredient",
    "recipes from a cuisine hierarchy using an ingredient",
    "recipes using a cooking technique",
    "recipes by an author using an ingredient",
    "popular or ranked recipes",
    "recipes under a time limit",
    "ingredients used in a cuisine",
    "authors of recipes in a cuisine",
    "subtypes or kinds of a cuisine",
    "recipes with one ingredient but not another",
    "optionally tagged recipe queries",
]

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

DEV_USERS = {
    "admin": {
        "username": "admin",
        "hashed_password": "$2b$12$G7AxYEbCTVwlOSdNEnFp3ugPe0Zrw/.CnpI/e4d5lsitmRJPZMcuu",
    }
}


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


def load_generator():
    """Load the vendored M8 generator helper if present; fall back to HF pipeline.

    The tests monkeypatch this exact function name to verify that the
    generator is loaded once in lifespan rather than inside a request.
    """
    package_root = __package__ or "api"

    candidates = [
        (f"{package_root}.m8_rag.generator", "load_generator"),
        (f"{package_root}.m8_rag.generator", "get_generator"),
        (f"{package_root}.m8_rag.generator", "create_generator"),
        (f"{package_root}.m8_rag", "load_generator"),
        (f"{package_root}.m8_rag", "get_generator"),
        (f"{package_root}.m8_rag", "create_generator"),
        (f"{package_root}.m8_rag.pipeline", "load_generator"),
        (f"{package_root}.m8_rag.pipeline", "get_generator"),
    ]

    for module_name, factory_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue

        factory = getattr(module, factory_name, None)

        if not callable(factory):
            continue

        try:
            return factory()
        except TypeError:
            return factory(os.getenv("GENERATOR_MODEL", "google/flan-t5-base"))

    return pipeline(
        "text2text-generation",
        model=os.getenv("GENERATOR_MODEL", "google/flan-t5-base"),
    )


def _unsupported_detail(exc: UnsupportedQueryError) -> dict:
    """Build the structured 422 detail for unsupported KG questions."""
    supported_patterns = (
        getattr(exc, "supported_patterns", None)
        or getattr(exc, "patterns", None)
        or SUPPORTED_PATTERNS
    )

    detail = UnsupportedQueryDetail(
        reason="unsupported_question",
        supported_patterns=list(supported_patterns),
    )

    return detail.model_dump()


def _authenticate_dev_user(username: str, password: str) -> bool:
    user = DEV_USERS.get(username)

    if not user:
        return False

    return pwd_context.verify(password, user["hashed_password"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Process-scoped resource setup and teardown.

    On startup: open the Neo4j Bolt driver, construct the Weaviate
    client, load the spaCy `en_core_web_sm` pipeline, load the
    flan-t5-base generator, and load the sentence-transformers embedder.
    Stash each on `app.state` so `Depends()` helpers can resolve them.
    """
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "password")
    weaviate_url = os.getenv("WEAVIATE_URL", "http://localhost:8080")
    spacy_model = os.getenv("SPACY_MODEL", "en_core_web_sm")
    embedding_model = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    app.state.neo4j_driver = GraphDatabase.driver(
        neo4j_uri,
        auth=(neo4j_user, neo4j_password),
    )
    app.state.weaviate_client = weaviate.Client(weaviate_url)
    app.state.nlp = spacy.load(spacy_model)
    app.state.generator = load_generator()
    app.state.embedder = SentenceTransformer(embedding_model)

    try:
        yield
    finally:
        app.state.neo4j_driver.close()


app = FastAPI(title="M10 Recipe Service", lifespan=lifespan)

web_origin = os.getenv("WEB_ORIGIN", "http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[web_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/auth/login", response_model=TokenResponse)
def login(req: LoginRequest) -> TokenResponse:
    """Issue a JWT for the hardcoded dev user fixture."""
    if not _authenticate_dev_user(req.username, req.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    return TokenResponse(
        access_token=create_access_token(subject=req.username),
        token_type="bearer",
    )


@app.get("/admin/echo")
def admin_echo(payload=Depends(require_admin_jwt)) -> dict:
    """JWT-only admin endpoint that echoes the decoded token payload."""
    return payload


@app.post(
    "/extract",
    response_model=ExtractResponse,
    dependencies=[Depends(require_api_key_or_jwt)],
)
def extract(req: ExtractRequest, nlp=Depends(get_nlp)) -> ExtractResponse:
    """Run spaCy NER on the input text; return entities ordered by `start`.

    Returns ExtractResponse with entities sorted by `start` ascending.
    """
    entities = extract_entities(req.text, nlp)

    return ExtractResponse(entities=entities)


@app.post(
    "/kg/query",
    response_model=KGResponse,
    dependencies=[Depends(require_api_key_or_jwt)],
)
def kg_query(req: KGRequest, session=Depends(get_session)) -> KGResponse:
    """Run the W9B mapper and execute the resulting Cypher.

    Returns KGResponse(cypher=..., rows=[r.data() for r in session.run(...)], count=len(rows)).
    UnsupportedQueryError → HTTPException(422, detail=UnsupportedQueryDetail(...).model_dump()).
    """
    try:
        cypher, params = wrap_kg_query(req.question)
    except UnsupportedQueryError as exc:
        raise HTTPException(
            status_code=422,
            detail=_unsupported_detail(exc),
        ) from exc

    params = params or {}
    result = session.run(cypher, **params)
    rows = [record.data() for record in result]

    return KGResponse(
        cypher=cypher,
        rows=rows,
        count=len(rows),
    )


@app.post(
    "/rag/answer",
    response_model=RAGResponse,
    dependencies=[Depends(require_api_key_or_jwt)],
)
def rag_answer(
    req: RAGRequest,
    weaviate_client=Depends(get_weaviate),
    generator=Depends(get_generator),
    embedder=Depends(get_embedder),
) -> RAGResponse:
    """Retrieve → assemble → generate → cite → grounding check.

    Returns RAGResponse with citations populated when a grounded answer
    is available, or the SENTINEL with empty citations when retrieval
    or citation extraction fails.
    """
    response = compose_rag(
        question=req.question,
        embedder=embedder,
        weaviate_client=weaviate_client,
        generator=generator,
        k=req.k,
    )

    return RAGResponse.model_validate(response)


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Liveness probe. Must NOT touch Neo4j or Weaviate."""
    return HealthResponse(status="ok")


@app.get("/readyz", response_model=ReadyDetail)
def readyz(
    session=Depends(get_session),
    weaviate_client=Depends(get_weaviate),
) -> ReadyDetail:
    """Readiness probe.

    Returns 200 only if `RETURN 1` against Neo4j AND `client.is_ready()`
    against Weaviate both succeed. Otherwise 503 with structured detail
    naming which backend failed.
    """
    detail = {
        "neo4j": "ok",
        "weaviate": "ok",
    }

    try:
        session.run("RETURN 1 AS ok", timeout=2).single()
    except Exception:
        detail["neo4j"] = "error"

    try:
        if not weaviate_client.is_ready():
            detail["weaviate"] = "error"
    except Exception:
        detail["weaviate"] = "error"

    ready_detail = ReadyDetail.model_validate(detail)

    if detail["neo4j"] != "ok" or detail["weaviate"] != "ok":
        raise HTTPException(
            status_code=503,
            detail=ready_detail.model_dump(),
        )

    return ready_detail