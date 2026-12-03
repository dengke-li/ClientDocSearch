from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StringConstraints

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CreateClientInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "first_name": "John",
                "last_name": "Doe",
                "email": "john.doe@neviswealth.com",
                "description": "Private banking client, interested in ESG funds.",
                "social_links": ["https://www.linkedin.com/in/johndoe"],
            }
        }
    )

    first_name: Annotated[NonEmpty, Field(max_length=100)]
    last_name: Annotated[NonEmpty, Field(max_length=100)]
    email: EmailStr
    description: Annotated[str | None, Field(max_length=5000)] = None
    social_links: Annotated[list[NonEmpty], Field(max_length=20)] = Field(
        default_factory=list
    )


class ClientOutput(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str = Field(
        json_schema_extra={"example": "0b9f2d5e-8f7e-4c1b-9a43-1f1c7e3c2a10"}
    )
    first_name: str = Field(json_schema_extra={"example": "John"})
    last_name: str = Field(json_schema_extra={"example": "Doe"})
    email: EmailStr = Field(json_schema_extra={"example": "john.doe@neviswealth.com"})
    description: str | None = None
    social_links: list[str] = Field(default_factory=list)
