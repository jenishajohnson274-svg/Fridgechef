"""FridgeChef FastAPI Backend — CRUD Inventory + Recipe & Food API Integrations."""

from contextlib import asynccontextmanager
import json
import os
from typing import Optional
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
import uvicorn

from database import Base, engine, get_db
from models import Favourite, Ingredient, Profile
from rag.router import get_rag_container, router as rag_router
from schemas import (
    FavouriteCreate,
    FavouriteResponse,
    FoodProduct,
    FoodSearchResponse,
    IngredientCreate,
    IngredientDeleteResponse,
    IngredientResponse,
    IngredientUpdate,
    NormalizedRecipe,
    ProfileResponse,
    ProfileUpdate,
    RecipeListResponse,
    UnsplashImageResponse,
)
from services import (
    fetch_unsplash_food_image,
    get_spoonacular_key,
    get_spoonacular_recipe_detail,
    get_themealdb_by_id,
    get_themealdb_random,
    get_unsplash_key,
    lookup_open_food_facts_barcode,
    search_open_food_facts,
    search_spoonacular_by_ingredients,
    search_themealdb,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure SQLite tables exist and FridgeChef RAG knowledge base is indexed on startup."""
    Base.metadata.create_all(bind=engine)
    try:
        get_rag_container().ensure_default_kb_ingested()
    except Exception:
        # Startup continues cleanly even if ingestion is triggered later via POST /ingest
        pass
    yield


app = FastAPI(
    title="FridgeChef API",
    description=(
        "FastAPI + SQLite backend for FridgeChef: My Fridge ingredient CRUD, "
        "TheMealDB recipes, optional Spoonacular pantry matching & nutrition, "
        "Open Food Facts packaged food & barcode lookup, and optional Unsplash food images."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ==================== CORS CONFIGURATION ====================
GITHUB_PAGES_ORIGIN = "https://jenishajohnson274-svg.github.io"
raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    f"{GITHUB_PAGES_ORIGIN},http://127.0.0.1:5500,http://localhost:5500",
).strip()

if raw_origins == "*":
    allowed_origins = ["*"]
    allow_credentials = False
else:
    allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    if GITHUB_PAGES_ORIGIN not in allowed_origins:
        allowed_origins.append(GITHUB_PAGES_ORIGIN)
    allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(_request: Request, exc: SQLAlchemyError):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Database error occurred: {str(exc)}"},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request validation failed.",
            "errors": jsonable_encoder(exc.errors()),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected internal server error occurred."},
    )


# ==================== HEALTH & ROOT ====================

@app.get("/", tags=["System"])
def read_root():
    """Welcome endpoint confirming the backend is running."""
    return {
        "status": "running",
        "message": "FridgeChef FastAPI backend is running.",
        "app": "FridgeChef API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "redoc_url": "/redoc",
        "health_url": "/health",
    }


@app.get("/health", tags=["System"])
def health_check():
    """Report backend status and external API configuration state (without exposing keys)."""
    return {
        "status": "ok",
        "database": "sqlite",
        "integrations": {
            "themealdb": True,
            "open_food_facts": True,
            "spoonacular_configured": bool(get_spoonacular_key()),
            "unsplash_configured": bool(get_unsplash_key()),
            "rag_gemini_configured": get_rag_container().llm.is_configured(),
            "rag_document_loaded": get_rag_container().vector_store.get_status().document_loaded,
        },
    }


# ==================== PART 1: INGREDIENT CRUD ENDPOINTS ====================

@app.post(
    "/ingredients",
    response_model=IngredientResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingredients (CRUD)"],
    summary="Create a new ingredient in My Fridge",
)
def create_ingredient(payload: IngredientCreate, db: Session = Depends(get_db)):
    item = Ingredient(
        name=payload.name,
        category=payload.category,
        quantity=payload.quantity,
        unit=payload.unit,
        expiry_date=payload.expiry_date,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@app.get(
    "/ingredients",
    response_model=list[IngredientResponse],
    tags=["Ingredients (CRUD)"],
    summary="Read all ingredients from My Fridge",
)
def get_all_ingredients(
    category: Optional[str] = Query(default=None, description="Optional category filter"),
    search: Optional[str] = Query(default=None, description="Optional case-insensitive name search"),
    db: Session = Depends(get_db),
):
    query = db.query(Ingredient)
    if category and category.lower() != "all":
        query = query.filter(Ingredient.category == category)
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        query = query.filter(Ingredient.name.ilike(pattern))
    return query.order_by(Ingredient.expiry_date.asc(), Ingredient.id.desc()).all()


@app.get(
    "/ingredients/{id}",
    response_model=IngredientResponse,
    tags=["Ingredients (CRUD)"],
    summary="Read a single ingredient by ID",
)
def get_ingredient(id: int, db: Session = Depends(get_db)):
    item = db.query(Ingredient).filter(Ingredient.id == id).first()
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Ingredient with id {id} not found.")
    return item


@app.put(
    "/ingredients/{id}",
    response_model=IngredientResponse,
    tags=["Ingredients (CRUD)"],
    summary="Update an existing ingredient by ID",
)
def update_ingredient(id: int, payload: IngredientUpdate, db: Session = Depends(get_db)):
    item = db.query(Ingredient).filter(Ingredient.id == id).first()
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Ingredient with id {id} not found.")

    update_data = payload.model_dump(exclude_unset=True)
    if not update_data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No fields provided for update.")

    for field, value in update_data.items():
        setattr(item, field, value)

    db.commit()
    db.refresh(item)
    return item


@app.delete(
    "/ingredients/{id}",
    response_model=IngredientDeleteResponse,
    tags=["Ingredients (CRUD)"],
    summary="Delete an ingredient by ID",
)
def delete_ingredient(id: int, db: Session = Depends(get_db)):
    item = db.query(Ingredient).filter(Ingredient.id == id).first()
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Ingredient with id {id} not found.")
    db.delete(item)
    db.commit()
    return IngredientDeleteResponse(message=f"Deleted ingredient '{item.name}' successfully.", deleted_id=id)


# ==================== PART 6: FAVOURITES & PROFILE IN SQLITE ====================

@app.get("/favourites", response_model=list[FavouriteResponse], tags=["User Data"])
def list_favourites(db: Session = Depends(get_db)):
    rows = db.query(Favourite).order_by(Favourite.created_at.desc()).all()
    results = []
    for row in rows:
        try:
            parsed = json.loads(row.recipe_data or "{}")
        except json.JSONDecodeError:
            parsed = {}
        results.append(
            FavouriteResponse(
                id=row.id,
                recipe_key=row.recipe_key,
                source=row.source,
                title=row.title,
                recipe_data=parsed,
                created_at=row.created_at,
            )
        )
    return results


@app.post("/favourites", response_model=FavouriteResponse, status_code=status.HTTP_201_CREATED, tags=["User Data"])
def save_favourite(payload: FavouriteCreate, db: Session = Depends(get_db)):
    existing = db.query(Favourite).filter(Favourite.recipe_key == payload.recipe_key).first()
    if existing:
        existing.title = payload.title
        existing.source = payload.source
        existing.recipe_data = json.dumps(payload.recipe_data)
        db.commit()
        db.refresh(existing)
        row = existing
    else:
        row = Favourite(
            recipe_key=payload.recipe_key,
            source=payload.source,
            title=payload.title,
            recipe_data=json.dumps(payload.recipe_data),
        )
        db.add(row)
        db.commit()
        db.refresh(row)

    return FavouriteResponse(
        id=row.id,
        recipe_key=row.recipe_key,
        source=row.source,
        title=row.title,
        recipe_data=payload.recipe_data,
        created_at=row.created_at,
    )


@app.delete("/favourites/{recipe_key}", tags=["User Data"])
def delete_favourite(recipe_key: str, db: Session = Depends(get_db)):
    row = db.query(Favourite).filter(Favourite.recipe_key == recipe_key).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Favourite recipe not found.")
    db.delete(row)
    db.commit()
    return {"message": "Favourite removed.", "recipe_key": recipe_key}


@app.get("/profile", response_model=ProfileResponse, tags=["User Data"])
def get_profile(db: Session = Depends(get_db)):
    profile = db.query(Profile).filter(Profile.id == 1).first()
    if not profile:
        profile = Profile(id=1, name="Home Chef", diet="All", servings=2, budget=100)
        db.add(profile)
        db.commit()
        db.refresh(profile)
    return profile


@app.put("/profile", response_model=ProfileResponse, tags=["User Data"])
def update_profile(payload: ProfileUpdate, db: Session = Depends(get_db)):
    profile = db.query(Profile).filter(Profile.id == 1).first()
    if not profile:
        profile = Profile(id=1)
        db.add(profile)
    profile.name = payload.name
    profile.diet = payload.diet
    profile.servings = payload.servings
    profile.budget = payload.budget
    db.commit()
    db.refresh(profile)
    return profile


# ==================== PART 2: THEMEALDB ROUTES ====================

@app.get(
    "/recipes/themealdb/search",
    response_model=RecipeListResponse,
    tags=["TheMealDB Recipes"],
    summary="Search recipes by name using TheMealDB",
)
async def themealdb_search(q: str = Query(default="", max_length=100, description="Recipe search term")):
    return await search_themealdb(q)


@app.get(
    "/recipes/themealdb/random",
    response_model=NormalizedRecipe,
    tags=["TheMealDB Recipes"],
    summary="Get a random recipe from TheMealDB for Surprise Me",
)
async def themealdb_random():
    return await get_themealdb_random()


@app.get(
    "/recipes/themealdb/{meal_id}",
    response_model=NormalizedRecipe,
    tags=["TheMealDB Recipes"],
    summary="Get full recipe details from TheMealDB by meal ID",
)
async def themealdb_details(meal_id: str):
    if not meal_id.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="meal_id is required.")
    return await get_themealdb_by_id(meal_id)


# ==================== PART 3: SPOONACULAR ROUTES ====================

@app.get(
    "/recipes/spoonacular/by-ingredients",
    response_model=RecipeListResponse,
    tags=["Spoonacular Recipes"],
    summary="Find matching recipes using available fridge ingredients (optional API key)",
)
async def spoonacular_by_ingredients(
    ingredients: Optional[str] = Query(
        default=None,
        description="Optional comma-separated ingredients. Defaults to all ingredients currently in My Fridge SQLite DB.",
    ),
    number: int = Query(default=8, ge=1, le=12),
    db: Session = Depends(get_db),
):
    if ingredients and ingredients.strip():
        ing_list = [part.strip() for part in ingredients.split(",") if part.strip()]
    else:
        db_items = db.query(Ingredient).all()
        ing_list = [item.name for item in db_items]
    return await search_spoonacular_by_ingredients(ing_list, number=number)


@app.get(
    "/recipes/spoonacular/{recipe_id}",
    response_model=NormalizedRecipe,
    tags=["Spoonacular Recipes"],
    summary="Get Spoonacular recipe details and nutrition information",
)
async def spoonacular_details(recipe_id: int):
    return await get_spoonacular_recipe_detail(recipe_id)


# ==================== PART 4: OPEN FOOD FACTS ROUTES ====================

@app.get(
    "/food-products/search",
    response_model=FoodSearchResponse,
    tags=["Open Food Facts"],
    summary="Search packaged food products via Open Food Facts",
)
async def openfoodfacts_search(
    q: str = Query(..., min_length=2, max_length=100, description="Product name or brand"),
    page_size: int = Query(default=8, ge=1, le=20),
):
    return await search_open_food_facts(q, page_size=page_size)


@app.get(
    "/food-products/barcode/{barcode}",
    response_model=FoodProduct,
    tags=["Open Food Facts"],
    summary="Lookup a packaged food product by barcode via Open Food Facts",
)
async def openfoodfacts_barcode(barcode: str):
    return await lookup_open_food_facts_barcode(barcode)


# ==================== PART 5: UNSPLASH IMAGE ROUTE ====================

@app.get(
    "/images/unsplash",
    response_model=UnsplashImageResponse,
    tags=["Unsplash Images"],
    summary="Fetch a fallback food image from Unsplash (optional API key)",
)
async def unsplash_food_image(q: str = Query(..., min_length=2, max_length=100, description="Food or recipe name")):
    return await fetch_unsplash_food_image(q)


# ==================== PART 7: FRIDGECHEF RAG CHATBOT ROUTES ====================

app.include_router(rag_router)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
