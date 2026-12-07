"""Shared schema for release assembly and serving."""
from pydantic import BaseModel, ConfigDict, Field


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(ClosedModel):
    registered_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=200)
    version: str = Field(pattern=r"^[1-9][0-9]*$", max_length=30)


class ReleaseEntry(ModelRef):
    run_id: str = Field(min_length=1)
    trained_at: str | None = None
    bundle: str
    bundle_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    snapshot: str
    snapshot_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    snapshot_id: str = Field(min_length=1)


class ReleaseManifest(ClosedModel):
    release_version: int = Field(ge=1, le=1)
    release_id: str = Field(min_length=1)
    default: ModelRef
    models: list[ReleaseEntry] = Field(min_length=1)
