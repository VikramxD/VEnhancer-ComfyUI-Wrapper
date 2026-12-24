"""Request and response types: the public contract of the API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

UpscaleModel = Literal[
    "flashvsr-plus", "relayvsr", "recavsr", "kandinsky-vsr", "seedvr2-3b", "seedvr2-7b", "realesrgan", "lanczos",
    "recavsr-int8", "kandinsky-vsr-q8", "seedvr2-3b-q8", "seedvr2-7b-q4",  # smaller weights
]
JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]

UPLOAD_ID = r"^[0-9a-f]{32}$"
HTTPS = r"^https://"


class Strict(BaseModel):
    """Reject unknown fields, so a typo is an error and not a silently ignored option."""

    model_config = ConfigDict(extra="forbid")


class Source(Strict):
    url: Optional[str] = Field(None, max_length=8192, pattern=r"^https?://", description="Public http(s) URL of the input video.")
    upload_id: Optional[str] = Field(None, pattern=UPLOAD_ID, description="Id returned by POST /v1/uploads.")

    @model_validator(mode="after")
    def _exactly_one(self):
        if (self.url is None) == (self.upload_id is None):
            raise ValueError("give exactly one of url or upload_id")
        return self


class Prepare(Strict):
    """Clean-up that runs before upscaling, at the source resolution."""

    deinterlace: bool = False
    denoise: Literal["none", "light", "medium", "strong"] = "none"
    stabilize: bool = False
    tonemap: bool = Field(False, description="Convert HDR (PQ or HLG) input to SDR. HDR input fails without it.")


class Upscale(Strict):
    model: UpscaleModel = "flashvsr-plus"
    scale: Optional[float] = Field(None, ge=1.0, le=4.0)
    height: Optional[int] = Field(None, ge=128, le=4320, description="Output height. Use instead of scale.")
    seed: int = Field(42, ge=0, le=2**31 - 1)
    motion: Literal["normal", "high"] = Field(
        "normal", description="'high' keeps more detail in fast motion and is slower. flashvsr-plus only."
    )

    @model_validator(mode="after")
    def _one_size(self):
        if self.scale is not None and self.height is not None:
            raise ValueError("give scale or height, not both")
        if self.scale is None and self.height is None:
            self.scale = 2.0
        if self.motion != "normal" and self.model != "flashvsr-plus":
            raise ValueError("motion is only supported by flashvsr-plus")
        return self


class Faces(Strict):
    """Restore faces with VividFace, after upscaling. It invents plausible detail, so keep it off for evidence."""

    strength: float = Field(0.7, gt=0, le=1, description="1 replaces the face, lower keeps more of the original.")


class Interpolate(Strict):
    """Raise the frame rate with RIFE 4.25."""

    fps: Optional[float] = Field(None, gt=0, le=240)
    factor: Optional[int] = Field(None, ge=2, le=8)

    @model_validator(mode="after")
    def _exactly_one(self):
        if (self.fps is None) == (self.factor is None):
            raise ValueError("give exactly one of fps or factor")
        return self


class Finish(Strict):
    """Finishing that runs last, at the output resolution."""

    deband: bool = False
    sharpen: float = Field(0.0, ge=0.0, le=1.0)
    lut_upload_id: Optional[str] = Field(None, pattern=UPLOAD_ID, description="A .cube file sent to /v1/uploads.")
    grain: int = Field(0, ge=0, le=50)
    loudness_lufs: Optional[float] = Field(None, ge=-40, le=-5, description="For example -14 for web, -23 for EBU R128.")


class Output(Strict):
    codec: Literal["h264", "h265", "av1", "prores"] = "h264"
    quality: Literal["draft", "standard", "high"] = "standard"
    bit_depth: Literal[8, 10] = 8
    audio: bool = True
    put_url: Optional[str] = Field(
        None, max_length=8192, pattern=HTTPS,
        description="Presigned https URL. The result is also sent there with HTTP PUT.",
    )

    @model_validator(mode="after")
    def _depth(self):
        if self.codec == "h264" and self.bit_depth == 10:
            raise ValueError("10-bit h264 does not play in most players; use h265, av1 or prores")
        return self


class JobRequest(Strict):
    source: Source
    prepare: Prepare = Field(default_factory=Prepare)
    upscale: Optional[Upscale] = Field(default_factory=Upscale)
    faces: Optional[Faces] = None
    interpolate: Optional[Interpolate] = None
    finish: Finish = Field(default_factory=Finish)
    output: Output = Field(default_factory=Output)
    webhook_url: Optional[str] = Field(None, max_length=2048, pattern=HTTPS)


class Job(BaseModel):
    id: str
    state: JobState = "queued"
    stage: str = "queued"
    progress: float = 0.0
    created_at: float
    updated_at: float
    error: Optional[str] = None
    result: Optional[dict] = None


class Upload(BaseModel):
    upload_id: str
    bytes: int
