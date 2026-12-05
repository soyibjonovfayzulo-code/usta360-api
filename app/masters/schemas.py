"""Request models and fixed vocabularies for accounts and the masters center."""

import re

from pydantic import BaseModel, Field, field_validator

# SPEC 16 professions (ids are stable; the app translates them).
PROFESSIONS = (
    "builder",
    "bricklayer",
    "plasterer",
    "tiler",
    "plumber",
    "electrician",
    "architect",
    "designer",
    "painter",
    "carpenter",
)
# Uzbekistan: 12 regions + Tashkent city + Karakalpakstan.
REGIONS = (
    "tashkent_city",
    "tashkent",
    "andijan",
    "bukhara",
    "fergana",
    "jizzakh",
    "khorezm",
    "namangan",
    "navoiy",
    "kashkadarya",
    "karakalpakstan",
    "samarkand",
    "syrdarya",
    "surkhandarya",
)
KINDS = ("individual", "team")
SORTS = ("rating", "experience", "recent")

EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
PHONE_RE = re.compile(r"^\+?[0-9][0-9 ()-]{6,19}$")
TELEGRAM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{4,31}$")

PASSWORD_MIN = 8
PASSWORD_MAX = 128


def normalize_email(value: str) -> str:
    email = value.strip().lower()
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise ValueError("invalid_email")
    return email


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def clean_phone(value: str | None) -> str | None:
    value = _clean_optional(value)
    if value is not None and not PHONE_RE.match(value):
        raise ValueError("invalid_phone")
    return value


class RegisterIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(min_length=PASSWORD_MIN, max_length=PASSWORD_MAX)
    name: str = Field(min_length=1, max_length=120)
    phone: str | None = Field(default=None, max_length=32)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        return normalize_email(v)

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str | None) -> str | None:
        return clean_phone(v)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name_required")
        return v


class LoginIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(min_length=1, max_length=PASSWORD_MAX)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        return normalize_email(v)


class MasterIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: str = "individual"
    profession: str
    experience_years: int = Field(ge=0, le=70)
    region: str
    city: str = Field(min_length=1, max_length=80)
    service_area: str = Field(default="", max_length=300)
    bio: str = Field(default="", max_length=2000)
    phone: str | None = Field(default=None, max_length=32)
    telegram: str | None = Field(default=None, max_length=40)

    @field_validator("name", "city")
    @classmethod
    def _required_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("required")
        return v

    @field_validator("service_area", "bio")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: str) -> str:
        if v not in KINDS:
            raise ValueError("invalid_kind")
        return v

    @field_validator("profession")
    @classmethod
    def _profession(cls, v: str) -> str:
        if v not in PROFESSIONS:
            raise ValueError("invalid_profession")
        return v

    @field_validator("region")
    @classmethod
    def _region(cls, v: str) -> str:
        if v not in REGIONS:
            raise ValueError("invalid_region")
        return v

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str | None) -> str | None:
        return clean_phone(v)

    @field_validator("telegram")
    @classmethod
    def _telegram(cls, v: str | None) -> str | None:
        v = _clean_optional(v)
        if v is None:
            return None
        v = v.removeprefix("https://t.me/").removeprefix("t.me/").lstrip("@")
        if not TELEGRAM_RE.match(v):
            raise ValueError("invalid_telegram")
        return v


class ReviewIn(BaseModel):
    rating: int = Field(ge=1, le=5)
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("required")
        return v


class ReportIn(BaseModel):
    reason: str = Field(min_length=3, max_length=500)
