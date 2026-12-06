from typing import Literal

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    conversation_id: int = Field(gt=0)
    rating: Literal["up", "down"]
    question: str = Field(min_length=1)


class FeedbackResponse(BaseModel):
    ok: bool = True
    pooled: bool
