"""Data that crosses a border: the storyboard from Claude, the user's answers and the replies of the API."""

from typing import Annotated, Literal

from fastapi import UploadFile
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter, model_validator

from videomaker.costs import Costs
from videomaker.voice import OPENAI_VOICES

# ---------- What the user chooses before the start ----------


class Preferences(BaseModel):
    length: Literal["short", "medium", "long"] = "medium"
    motion: Literal["calm", "normal", "lively"] = "normal"
    look: Literal["auto", "light", "dark", "colorful"] = "auto"
    format: Literal["wide", "tall", "square"] = "wide"
    language: Literal["auto", "cs", "en", "sk", "de", "pl", "fr", "es"] = "auto"
    audience: Literal["auto", "beginners", "experts", "children"] = "auto"
    tone: Literal["auto", "factual", "friendly", "sales"] = "auto"
    color: str = Field("", pattern=r"^(#[0-9a-fA-F]{6})?$")  # empty: no wish
    note: str = Field("", max_length=2000)
    voice_id: str = Field("", pattern=r"^[A-Za-z0-9_-]{0,64}$")  # goes into a URL; empty: the preset voice
    voice_name: str = Field("", max_length=200)  # only to be shown
    tempo: Literal["slow", "normal", "fast"] = "normal"


class Settings(Preferences):
    voice: Literal["openai", "elevenlabs", "none"] = "openai"
    auto: bool = False  # approve both reviews unless something is wrong


class NewProject(Settings):
    files: list[UploadFile] = []
    source: str | None = None  # instead of files: the project whose documents to use again

    @model_validator(mode="after")
    def _known_voice(self):
        if self.voice == "openai" and self.voice_id and self.voice_id not in OPENAI_VOICES:
            raise ValueError("Unknown OpenAI voice")
        return self


# ---------- Storyboard: Claude fills it in, the descriptions are part of its instructions ----------


class Scene(BaseModel):
    title: str
    text: str = Field(description="Exact on-screen text")
    visual: str = Field(description="What is shown and how it moves, including all data the scene needs")
    narration: str = Field(description="Voice-over text, empty for a scene without voice")
    duration: float = Field(ge=3, le=20, description="Seconds")


class Storyboard(BaseModel):
    title: str
    style: str = Field(description="Shared palette, type, layout and motion")
    scenes: list[Scene] = Field(min_length=1)


# ---------- The user's answers to the two reviews ----------

Feedback = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ApproveStoryboard(BaseModel):
    action: Literal["approve"]
    storyboard: Storyboard | None = None  # None: approved without edits


class ReviseStoryboard(BaseModel):
    action: Literal["revise"]
    feedback: Feedback


class ApproveScenes(BaseModel):
    action: Literal["approve"]


class ReviseScenes(BaseModel):
    action: Literal["revise"]
    feedback: dict[int, Feedback] = Field(min_length=1)  # by scene index


StoryboardAnswer = TypeAdapter(Annotated[ApproveStoryboard | ReviseStoryboard, Field(discriminator="action")])
ScenesAnswer = TypeAdapter(Annotated[ApproveScenes | ReviseScenes, Field(discriminator="action")])

# ---------- API ----------

Status = Literal["running", "review", "failed", "done"]


class StoryboardAsk(BaseModel):
    type: Literal["storyboard"]
    storyboard: Storyboard
    error: str | None


class ScenePreview(BaseModel):
    index: int
    title: str
    problems: list[str]
    video_url: str | None


class ScenesAsk(BaseModel):
    type: Literal["scenes"]
    scenes: list[ScenePreview]
    error: str | None


class Progress(BaseModel):
    done: int
    total: int


class Project(BaseModel):
    id: str
    name: str
    title: str | None  # None: no storyboard yet
    document: str  # the same for all videos made from the same files
    settings: Settings
    status: Status
    step: str | None = None
    progress: Progress | None = None
    error: str | None = None
    ask_id: str | None = None
    ask: StoryboardAsk | ScenesAsk | None = None
    video_url: str | None = None
    costs: Costs | None  # None: unknown


class ProjectCard(BaseModel):
    id: str
    name: str
    title: str | None
    document: str
    settings: Settings
    status: Status
    video_url: str | None
    usd: float | None
