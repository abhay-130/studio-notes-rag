"""FastAPI application for ingesting and querying architecture notes."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from app.chunker import Chunk, chunk_markdown
from app.retriever import HybridRetriever, RankedChunk

SEED_DOCUMENTS = [
    {
        "workspace_id": "studio_barch",
        "doc_title": "North-Light Studio: Climate Retrofit",
        "markdown": """# Existing Conditions
The 1960s studio block has a deep north-facing plan, single-glazed steel windows, and high winter heat loss. Keep the existing brick piers and repair the lime mortar rather than replacing the facade.

## Daylight and Glazing
The north sawtooth roof provides diffuse daylight. Add insulated secondary glazing while retaining the original steel frames. A target work-plane illuminance of 300 lux is suitable for the model-making benches; avoid direct low-angle glare at the pin-up wall.

## Passive Comfort
External operable shading is unnecessary on the north elevation, but the west workshop needs adjustable vertical fins. Provide cross-ventilation through high-level north lights and low-level courtyard openings. The proposed summer comfort strategy uses night purging before mechanical cooling.

## Material Reuse
Salvage the oak studio doors and terrazzo stair treads. Reclaimed brick can be used for courtyard seat walls after testing for frost damage. Record quantities before demolition and store reusable components under cover.
""",
    },
    {
        "workspace_id": "studio_barch",
        "doc_title": "Courtyard Housing: Massing Review",
        "markdown": """# Site and Orientation
The infill parcel fronts a noisy arterial road to the south and a quieter lane to the north. Place shared circulation on the southern edge as an acoustic buffer and orient primary living rooms toward the planted courtyard.

## Daylight and Setbacks
The 1:1.5 height-to-distance study keeps the winter solstice sun above the opposite block for most of the courtyard. Step the upper two floors back by 2.4 metres on the east wing to protect morning daylight to neighboring kitchens.

## Accessible Ground Floor
Keep a continuous step-free route from the street to the community room and courtyard. A 1:20 ramp is preferred where the level change permits; provide resting landings and clear turning space at the entrance.

## Landscape and Water
Use a 35 percent permeable-ground target across the courtyard. Rain gardens at downpipe outlets slow runoff, while a shallow planted swale directs overflow to the site detention tank.
""",
    },
    {
        "workspace_id": "studio_barch",
        "doc_title": "Timber Atelier: Research Notes",
        "markdown": """# Structural Grid
The timber atelier uses a 6.0 metre by 3.6 metre planning grid. Glulam portal frames span the long direction, with a braced service core resisting lateral loads. Keep service penetrations out of the beam haunch zones.

## Fire and Egress
The design review flags protected stair enclosures and clear exit discharge as early coordination items. Confirm occupancy classification and travel distances against the adopted code edition with the local authority before design development.

## Envelope Mock-up
Test the rainscreen cavity, insect mesh, and window flashing as one full-scale corner mock-up. Photograph each interface before closing the assembly and include a drainage path at every horizontal interruption.
""",
    },
    {
        "workspace_id": "urban_lab",
        "doc_title": "URDPFI Field Notes: Transit-Oriented District",
        "markdown": """# Station Catchment
Map a 500 metre and 800 metre walking catchment from the station entrances, following the actual street network rather than circular buffers. The north catchment is severed by a rail yard; a new pedestrian underpass would reconnect the market street.

## Density and Mixed Use
Concentrate higher floor-area ratios within the walkable station catchment and transition to lower-rise housing at the existing neighborhood edge. Place active ground-floor uses on streets carrying the highest pedestrian flows and retain small plot frontages where possible.

## Street and Block Structure
Short blocks and frequent crossings improve route choice. Test a maximum block length of 120 metres in the redevelopment parcels, with mid-block passages where a superblock cannot be subdivided.

## Public Space
Provide a shaded civic square within a five-minute walk of the station. Trees, seating, drinking water, and continuous accessible paths support everyday use; reserve a clear emergency access route around the event area.
""",
    },
    {
        "workspace_id": "urban_lab",
        "doc_title": "NBC 2016: Life Safety Coordination Notes",
        "markdown": """# Occupancy and Egress
Confirm the building occupancy group and occupant load before fixing exit capacity. The number, width, separation, and travel distance of exits must be checked against the applicable NBC 2016 provisions and local amendments.

## Fire Separation
Coordinate fire-resistance ratings for structural elements, shafts, and compartment walls with the building use and height. Seal service penetrations through rated assemblies using tested fire-stop systems and maintain the fire-safety drawings with the permit set.

## Accessible Circulation
Provide a continuous accessible route from the site entrance to occupied public floors. Coordinate lift access, door clearances, refuge provisions, and accessible toilet locations with the applicable accessibility requirements.

## Fire Service Access
Keep the fire appliance approach and hard-standing unobstructed. Confirm turning geometry and access widths with the fire service authority; do not treat landscape planting as an acceptable substitute for a verified access plan.
""",
    },
    {
        "workspace_id": "urban_lab",
        "doc_title": "Research Digest: Blue-Green Streets",
        "markdown": """# Runoff Management
The reviewed papers favor a treatment train: source control at plots, curbside bioretention, and a downstream detention space. Size facilities from local rainfall data and soil infiltration tests rather than applying a generic storage depth.

## Heat and Tree Canopy
Continuous tree canopy can reduce pedestrian radiant heat exposure, especially along exposed walking routes. Select species for rooting volume, drought tolerance, and maintenance capacity; protect sightlines at crossings.

## Evaluation Method
Compare pre- and post-intervention runoff volume, peak flow, surface temperature, and pedestrian counts. Record baseline conditions in the same season and disclose monitoring gaps when reporting outcomes.
""",
    },
]


class IngestRequest(BaseModel):
    workspace_id: str = Field(min_length=1, max_length=128)
    doc_title: str = Field(min_length=1, max_length=512)
    markdown: str = Field(min_length=1)


class QueryRequest(BaseModel):
    workspace_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    chunk_id: str
    doc_title: str
    section_heading: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]


def _citation(chunk: Chunk) -> Citation:
    return Citation(
        chunk_id=chunk.id,
        doc_title=chunk.doc_title,
        section_heading=chunk.section_heading,
    )


def _fallback_answer(question: str, results: list[RankedChunk]) -> str:
    if not results:
        return "I could not find supporting notes in this workspace."
    best = results[0].chunk
    excerpt = best.content.split("\n\n", 1)[-1].strip()
    return f"{excerpt} [citation: {best.id}]"


def _gemini_prompt(question: str, results: list[RankedChunk]) -> str:
    context = "\n\n".join(
        f"[{result.chunk.id}] {result.chunk.content}" for result in results
    )
    return (
        "Answer only from the provided architecture and planning notes. "
        "Cite factual claims inline using [chunk_id]. If unsupported, say so.\n\n"
        f"Question: {question}\n\nNotes:\n{context}"
    )


def _gemini_answer(question: str, results: list[RankedChunk]) -> str:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=_gemini_prompt(question, results),
    )
    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty answer")
    cited_ids = [result.chunk.id for result in results]
    if not any(f"[{chunk_id}]" in answer for chunk_id in cited_ids):
        answer += f" [citation: {cited_ids[0]}]"
    return answer


def _gemini_stream(question: str, results: list[RankedChunk]) -> Iterator[str]:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    stream = client.models.generate_content_stream(
        model="gemini-2.0-flash",
        contents=_gemini_prompt(question, results),
    )
    for response in stream:
        if response.text:
            yield response.text


def _sse(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def create_app() -> FastAPI:
    app = FastAPI(
        title="Studio Notes Hybrid RAG",
        version="1.0.0",
        description="Tenant-scoped hybrid retrieval for architecture and planning notes.",
    )
    seeded_chunks: list[Chunk] = []
    for document in SEED_DOCUMENTS:
        seeded_chunks.extend(
            chunk_markdown(
                document["markdown"],
                document["doc_title"],
                document["workspace_id"],
            )
        )
    app.state.retriever = HybridRetriever(seeded_chunks)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ingest")
    async def ingest(payload: IngestRequest) -> dict[str, object]:
        chunks = chunk_markdown(
            payload.markdown, payload.doc_title, payload.workspace_id
        )
        if not chunks:
            raise HTTPException(status_code=422, detail="No content to ingest")
        app.state.retriever.add_chunks(chunks)
        return {
            "workspace_id": payload.workspace_id,
            "doc_title": payload.doc_title,
            "chunks_ingested": len(chunks),
            "chunk_ids": [chunk.id for chunk in chunks],
        }

    @app.post("/query", response_model=QueryResponse)
    async def query(
        payload: QueryRequest,
        request: Request,
        accept: Annotated[str | None, Header()] = None,
    ):
        results = app.state.retriever.retrieve(
            payload.question, payload.workspace_id, payload.top_k
        )
        citations = [_citation(result.chunk) for result in results]
        if "text/event-stream" in (accept or request.headers.get("accept", "")):

            def events() -> Iterator[str]:
                answer_parts: list[str] = []
                if os.getenv("GEMINI_API_KEY"):
                    try:
                        for piece in _gemini_stream(payload.question, results):
                            answer_parts.append(piece)
                            yield _sse("token", {"text": piece})
                    except APIError as exc:
                        yield _sse("warning", {"detail": str(exc)})
                if not answer_parts:
                    fallback = _fallback_answer(payload.question, results)
                    for word in fallback.split(" "):
                        piece = f"{word} "
                        answer_parts.append(piece)
                        yield _sse("token", {"text": piece})
                answer = "".join(answer_parts).strip()
                cited_ids = [result.chunk.id for result in results]
                if cited_ids and not any(f"[{chunk_id}]" in answer for chunk_id in cited_ids):
                    citation = f" [citation: {cited_ids[0]}]"
                    yield _sse("token", {"text": citation})
                yield _sse(
                    "citations",
                    [item.model_dump() for item in citations],
                )
                yield _sse("done", {})

            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        if os.getenv("GEMINI_API_KEY"):
            try:
                answer = _gemini_answer(payload.question, results)
            except APIError as exc:
                raise HTTPException(
                    status_code=502, detail=f"Answer generation failed: {exc}"
                ) from exc
        else:
            answer = (
                _fallback_answer(payload.question, results)
            )
        return QueryResponse(answer=answer, citations=citations)

    return app


app = create_app()
