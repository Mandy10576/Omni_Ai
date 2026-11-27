"""Structured-output presets: LLM must return JSON that matches these Pydantic schemas."""
from typing import Literal

from pydantic import BaseModel, Field


class SentimentResult(BaseModel):
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    confidence: float = Field(ge=0, le=1)
    key_phrases: list[str]
    reasoning: str


class EntityResult(BaseModel):
    people: list[str]
    organizations: list[str]
    locations: list[str]
    dates: list[str]
    summary: str


class TicketTriage(BaseModel):
    category: Literal["bug", "billing", "feature_request", "account", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str
    needs_human: bool
    suggested_reply: str


PRESETS: dict[str, dict] = {
    "sentiment": {
        "schema": SentimentResult,
        "title": "Sentiment analysis",
        "system": "You analyse the sentiment of the user's text. Be precise and calibrated.",
        "example": "The app is beautiful but it crashes every time I upload a PDF.",
    },
    "entities": {
        "schema": EntityResult,
        "title": "Entity extraction",
        "system": "Extract named entities exactly as written in the text. Use empty lists if none.",
        "example": "On 3 March 2025 Sundar Pichai announced new Gemini models at Google I/O in Mountain View.",
    },
    "ticket": {
        "schema": TicketTriage,
        "title": "Support ticket triage",
        "system": "You triage customer support tickets and draft a short, polite reply.",
        "example": "I was charged twice this month and nobody replies to my emails!!",
    },
}
