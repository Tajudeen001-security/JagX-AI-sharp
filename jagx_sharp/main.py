"""FastAPI application entry point for JagX AI Sharp."""

from __future__ import annotations

import base64
import binascii
import hmac
import io
import uuid
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from jagx_sharp.agent import Agent
from jagx_sharp.config import get_settings
from jagx_sharp.policy import robotics_safety_response
from jagx_sharp.providers import ProviderUnavailable
from jagx_sharp.research import ResearchUnavailable
from jagx_sharp.schemas import ChatMessage, ChatRequest, ChatResponse, RoboticsPlanRequest

settings = get_settings()
if settings.environment.lower() == "production" and not settings.api_key:
    raise RuntimeError("JAGX_API_KEY must be configured in production")

app = FastAPI(
    title=settings.app_name,
    version="0.2.0",
    description="JagX & JRILICENSE multimodal AI gateway and agent foundation.",
    docs_url=None if settings.environment.lower() == "production" else "/docs",
    redoc_url=None if settings.environment.lower() == "production" else "/redoc",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def protect_api(request: Request, call_next: Any):
    if settings.api_key and request.url.path not in {"/health"}:
        supplied = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(supplied, settings.api_key):
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


def _sanitize_image_bytes(raw: bytes, expected_mime: str) -> str:
    """Validate an image, normalize orientation, strip metadata, and return a clean data URL."""
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the configured size limit")

    mime_by_format = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()

        with Image.open(io.BytesIO(raw)) as image:
            actual_mime = mime_by_format.get(image_format)
            if actual_mime != expected_mime:
                raise HTTPException(status_code=400, detail="Image bytes do not match the declared format")
            if image.width * image.height > 30_000_000:
                raise HTTPException(status_code=413, detail="Image dimensions are too large")

            image = ImageOps.exif_transpose(image)
            has_alpha = "A" in image.getbands() or image.info.get("transparency") is not None
            clean_mode = "RGBA" if has_alpha and image_format != "JPEG" else "RGB"
            clean_image = image.convert(clean_mode)
            sanitized = io.BytesIO()
            save_options: dict[str, Any] = {"format": image_format}
            if image_format == "JPEG":
                save_options["quality"] = 90
            clean_image.save(sanitized, **save_options)
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded bytes are not a valid supported image") from exc

    encoded = base64.b64encode(sanitized.getvalue()).decode("ascii")
    return f"data:{expected_mime};base64,{encoded}"


def _validate_message_images(messages: list[ChatMessage]) -> None:
    for message in messages:
        if not isinstance(message.content, list):
            continue
        for part in message.content:
            if part.get("type") == "text":
                continue
            if part.get("type") != "image_url":
                raise HTTPException(status_code=400, detail="Unsupported multimodal content type")
            image_url = part.get("image_url", {})
            url = image_url.get("url", "") if isinstance(image_url, dict) else ""
            if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
                raise HTTPException(
                    status_code=400,
                    detail="Only user-uploaded base64 data:image URLs are accepted",
                )
            header = url.split(",", 1)[0]
            mime = header.replace("data:", "", 1).split(";", 1)[0]
            if mime not in {"image/jpeg", "image/png", "image/webp"} or ";base64" not in header:
                raise HTTPException(
                    status_code=415,
                    detail="Only base64 JPEG, PNG, and WebP images are accepted",
                )
            try:
                raw = base64.b64decode(url.split(",", 1)[1], validate=True)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(status_code=400, detail="Invalid image encoding") from exc
            if isinstance(image_url, dict):
                image_url["url"] = _sanitize_image_bytes(raw, mime)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "JagX AI Sharp", "version": "0.2.0"}


@app.get("/v1/capabilities")
async def capabilities() -> dict[str, Any]:
    from jagx_sharp.providers import ModelGateway

    gateway = ModelGateway(settings)
    return {
        "product": "JagX AI Sharp",
        "version": "0.2.0",
        "configured_providers": gateway.available(),
        "default_provider": settings.default_provider,
        "model_routes": {
            "jagx_owned_text": (
                settings.jagx_model_id if "jagx_model" in gateway.available() else None
            ),
            "cloudflare_text": (
                settings.cloudflare_ai_model if "cloudflare" in gateway.available() else None
            ),
            "cloudflare_vision": (
                settings.cloudflare_vision_model if "cloudflare" in gateway.available() else None
            ),
        },
        "task_modes": [
            "chat", "research", "engineering", "coding", "agent",
            "education", "data_science", "product_design"
        ],
        "features": {
            "text_chat": True,
            "image_input": True,
            "jagx_owned_text_model": "jagx_model" in gateway.available(),
            "web_research": bool(settings.tavily_api_key),
            "engineering_mode": True,
            "specialist_modes": True,
            "reasoning_effort_controls": True,
            "task_aware_model_routing": True,
            "optional_same_model_verification": True,
            "bounded_agent_tools": "cloudflare" in gateway.available(),
            "agent_tool_provider": (
                "cloudflare"
                if "cloudflare" in gateway.available()
                else None
            ),
            "agent_tools": (
                ["calculator", "project_plan", "get_capabilities"]
                if "cloudflare" in gateway.available()
                else []
            ),
            "agent_execution_scope": (
                "calculator-and-non-executing-project-plan-only"
                if "cloudflare" in gateway.available()
                else None
            ),
            "robotics_planning": "simulation-proposal-only",
            "direct_device_control": False,
            "audio_input": False,
            "video_input": False,
            "browser_or_mouse_control": False,
        },
    }


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    _validate_message_images(payload.messages)
    try:
        result = await Agent(settings).run(payload)
    except ResearchUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ChatResponse(
        id=f"jxs_{uuid.uuid4().hex}",
        provider=str(result["provider"]),
        model=str(result["model"]),
        mode=payload.mode,
        output=str(result["output"]),
        sources=result["sources"],
        safety=result["safety"],
        quality_check=result.get("quality_check"),
        provider_metadata=result.get("provider_metadata", {}),
    )


@app.post("/v1/vision/analyze", response_model=ChatResponse)
async def analyze_image(
    file: UploadFile = File(...),  # noqa: B008
    question: str = Form(default="Describe this image carefully. Separate what is visible from what is uncertain."),
    provider: str | None = Form(default=None),
) -> ChatResponse:
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image")
    raw = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds the configured size limit")

    data_url = f"data:{file.content_type};base64,{base64.b64encode(raw).decode('ascii')}"
    payload = ChatRequest(
        mode="engineering" if "design" in question.lower() or "prototype" in question.lower() else "chat",
        provider=provider,
        messages=[
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": question[:2000]},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            )
        ],
    )
    return await chat(payload)


@app.post("/v1/robotics/plan")
async def robotics_plan(payload: RoboticsPlanRequest) -> dict[str, Any]:
    prompt = (
        "Prepare a simulation-only, reviewable robotics engineering proposal. Do not provide "
        "actuator commands. Include requirements, sensor assumptions, a modular architecture, "
        "simulation scenarios, failure handling, validation metrics, and human override points.\n\n"
        f"Platform: {payload.platform}\n"
        f"Objective: {payload.objective}\n"
        f"Environment: {payload.environment_description or 'Not specified'}"
    )
    request = ChatRequest(
        mode="engineering",
        messages=[ChatMessage(role="user", content=prompt)],
        provider=payload.provider,
        model=payload.model,
        reasoning_effort=payload.reasoning_effort,
        max_output_tokens=payload.max_output_tokens,
    )
    try:
        result = await Agent(settings).run(request)
    except ProviderUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "status": "proposal",
        "platform": payload.platform,
        "provider": result["provider"],
        "model": result["model"],
        "proposal": result["output"],
        "safety": robotics_safety_response(payload.simulation_only),
    }
