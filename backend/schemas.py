"""Pydantic v2 request and response schemas for FridgeChef API validation."""

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


CANONICAL_CATEGORIES = {
    "vegetables": "Vegetables",
    "fruits": "Fruits",
    "dairy products": "Dairy Products",
    "dairy": "Dairy Products",
    "grains": "Grains",
    "eggs": "Eggs",
    "meat": "Meat",
    "spices": "Spices",
    "others": "Others",
}


def validate_iso_date(value: str) -> str:
    """Validate that a date string strictly follows YYYY-MM-DD."""
    cleaned = value.strip()
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("expiry_date must be a valid date in YYYY-MM-DD format") from exc
    return cleaned


def normalize_category(value: str) -> str:
    """Trim and normalize standard FridgeChef ingredient categories."""
    cleaned = value.strip()
    if len(cleaned) < 2 or len(cleaned) > 60:
        raise ValueError("category must be between 2 and 60 characters")
    return CANONICAL_CATEGORIES.get(cleaned.lower(), cleaned)


# ==================== INGREDIENT CRUD SCHEMAS ====================

class IngredientBase(BaseModel):
    name: str = Field(..., min_length=2, max_length=120, examples=["Spinach"])
    category: str = Field(..., min_length=2, max_length=60, examples=["Vegetables"])
    quantity: float = Field(..., gt=0, le=100000, examples=[250])
    unit: str = Field(default="pcs", min_length=1, max_length=30, examples=["g"])
    expiry_date: str = Field(..., examples=["2026-12-15"])

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Ingredient name must be at least 2 characters")
        return cleaned

    @field_validator("category")
    @classmethod
    def clean_category(cls, v: str) -> str:
        return normalize_category(v)

    @field_validator("unit")
    @classmethod
    def clean_unit(cls, v: str) -> str:
        cleaned = v.strip()
        return cleaned or "pcs"

    @field_validator("expiry_date")
    @classmethod
    def clean_expiry(cls, v: str) -> str:
        return validate_iso_date(v)


class IngredientCreate(IngredientBase):
    """Payload to create a new fridge ingredient."""
    pass


class IngredientUpdate(BaseModel):
    """Payload to update an existing fridge ingredient (supports full or partial updates)."""

    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    category: Optional[str] = Field(default=None, min_length=2, max_length=60)
    quantity: Optional[float] = Field(default=None, gt=0, le=100000)
    unit: Optional[str] = Field(default=None, min_length=1, max_length=30)
    expiry_date: Optional[str] = Field(default=None)

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Ingredient name must be at least 2 characters")
        return cleaned

    @field_validator("category")
    @classmethod
    def clean_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return normalize_category(v)

    @field_validator("unit")
    @classmethod
    def clean_unit(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or "pcs"

    @field_validator("expiry_date")
    @classmethod
    def clean_expiry(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return validate_iso_date(v)


class IngredientResponse(IngredientBase):
    """Ingredient record returned by the API."""

    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class IngredientDeleteResponse(BaseModel):
    message: str
    deleted_id: int


# ==================== FAVOURITES & PROFILE SCHEMAS ====================

class FavouriteCreate(BaseModel):
    recipe_key: str = Field(..., min_length=1, max_length=120)
    source: str = Field(default="local", min_length=1, max_length=30)
    title: str = Field(..., min_length=1, max_length=200)
    recipe_data: dict[str, Any] = Field(default_factory=dict)


class FavouriteResponse(BaseModel):
    id: int
    recipe_key: str
    source: str
    title: str
    recipe_data: dict[str, Any]
    created_at: datetime


class ProfileUpdate(BaseModel):
    name: str = Field(default="Home Chef", min_length=1, max_length=100)
    diet: str = Field(default="All", min_length=1, max_length=50)
    servings: int = Field(default=2, ge=1, le=20)
    budget: int = Field(default=100, ge=10, le=10000)

    @field_validator("name")
    @classmethod
    def clean_profile_name(cls, v: str) -> str:
        cleaned = v.strip()
        return cleaned or "Home Chef"


class ProfileResponse(ProfileUpdate):
    id: int
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==================== EXTERNAL API SCHEMAS ====================

class RecipeIngredientItem(BaseModel):
    name: str
    amount: str = ""


class ImageAttribution(BaseModel):
    provider: str
    photographer_name: Optional[str] = None
    photographer_url: Optional[str] = None
    unsplash_url: Optional[str] = None


class NutritionInfo(BaseModel):
    calories: Optional[str] = None
    protein: Optional[str] = None
    carbs: Optional[str] = None
    fat: Optional[str] = None
    fiber: Optional[str] = None
    sugar: Optional[str] = None
    summary: Optional[str] = None


class NormalizedRecipe(BaseModel):
    id: str
    external_id: str
    source: str
    name: str
    image: Optional[str] = None
    image_attribution: Optional[ImageAttribution] = None
    categories: list[str] = Field(default_factory=list)
    area: Optional[str] = None
    prep_time: int = 10
    cook_time: int = 20
    servings: int = 2
    difficulty: str = "Medium"
    estimated_cost: Optional[int] = None
    description: str = ""
    ingredients: list[RecipeIngredientItem] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)
    used_ingredients: list[str] = Field(default_factory=list)
    missed_ingredients: list[str] = Field(default_factory=list)
    used_ingredient_count: Optional[int] = None
    missed_ingredient_count: Optional[int] = None
    nutrition: Optional[NutritionInfo] = None
    source_url: Optional[str] = None
    youtube_url: Optional[str] = None


class RecipeListResponse(BaseModel):
    source: str
    configured: bool = True
    message: Optional[str] = None
    recipes: list[NormalizedRecipe] = Field(default_factory=list)


class FoodProduct(BaseModel):
    barcode: str
    name: str
    brands: str = ""
    categories: str = ""
    suggested_fridge_category: str = "Others"
    quantity_text: str = ""
    image: Optional[str] = None
    ingredients_text: str = ""
    allergens: str = ""
    nutriscore_grade: Optional[str] = None
    nova_group: Optional[int] = None
    nutrition_per_100g: NutritionInfo = Field(default_factory=NutritionInfo)


class FoodSearchResponse(BaseModel):
    query: str
    count: int
    products: list[FoodProduct] = Field(default_factory=list)


class UnsplashImageResponse(BaseModel):
    configured: bool
    query: str
    image_url: Optional[str] = None
    attribution: Optional[ImageAttribution] = None
    message: Optional[str] = None
