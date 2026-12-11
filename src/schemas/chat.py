from pydantic import BaseModel, Field, ConfigDict


class ChatRequest(BaseModel):
    """Schema for incoming chatbot questions."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="User's question about enterprise policies."
    )


class ChatResponse(BaseModel):
    """Schema for chatbot responses."""

    answer: str = Field(
        ...,
        description="Generated answer based on enterprise policy documents."
    )

    sources: list[str] = Field(
        default_factory=list,
        description="References to the source documents."
    )
