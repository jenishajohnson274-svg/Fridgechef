"""SQLAlchemy ORM models for FridgeChef SQLite storage."""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from database import Base


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


class Ingredient(Base):
    """Represents an ingredient stored in the user's My Fridge inventory."""

    __tablename__ = "ingredients"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(120), nullable=False, index=True)
    category = Column(String(60), nullable=False, index=True)
    quantity = Column(Float, nullable=False)
    unit = Column(String(30), nullable=False, default="pcs")
    expiry_date = Column(String(10), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class Favourite(Base):
    """Represents a user's saved favourite recipe (local or external API)."""

    __tablename__ = "favourites"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    recipe_key = Column(String(120), unique=True, nullable=False, index=True)
    source = Column(String(30), nullable=False, default="local")
    title = Column(String(200), nullable=False)
    recipe_data = Column(Text, nullable=False, default="{}")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class Profile(Base):
    """Represents the user's Chef Profile preferences."""

    __tablename__ = "profiles"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False, default="Home Chef")
    diet = Column(String(50), nullable=False, default="All")
    servings = Column(Integer, nullable=False, default=2)
    budget = Column(Integer, nullable=False, default=100)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
