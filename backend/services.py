"""External food & recipe API service clients (TheMealDB, Spoonacular, Open Food Facts, Unsplash)."""

import os
import re
from typing import Any, Optional
import httpx
from fastapi import HTTPException, status

from schemas import (
    FoodProduct,
    FoodSearchResponse,
    ImageAttribution,
    NormalizedRecipe,
    NutritionInfo,
    RecipeIngredientItem,
    RecipeListResponse,
    UnsplashImageResponse,
)

REQUEST_TIMEOUT = 20.0
OFF_USER_AGENT = "FridgeChef/1.0 (https://github.com/fridgechef; college-project)"


def get_themealdb_key() -> str:
    return os.getenv("THEMEALDB_API_KEY", "1").strip() or "1"


def get_spoonacular_key() -> str:
    return os.getenv("SPOONACULAR_API_KEY", "").strip()


def get_unsplash_key() -> str:
    return os.getenv("UNSPLASH_ACCESS_KEY", "").strip()


def _strip_html(raw: Optional[str]) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", text).strip()


def _split_instructions(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    lines = [line.strip() for line in re.split(r"\r?\n+", raw) if line.strip()]
    cleaned: list[str] = []
    for line in lines:
        # Remove leading "STEP 1:" or "1." markers if already numbered.
        step = re.sub(r"^(?:step\s*\d+[:.)\-]?\s*|\d+[.)]\s*)", "", line, flags=re.IGNORECASE).strip()
        if step and not re.fullmatch(r"step\s*\d+", line, flags=re.IGNORECASE):
            cleaned.append(step)
    if len(cleaned) == 1 and len(cleaned[0]) > 220:
        # Fallback split on sentences if instructions came as one large paragraph.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned[0]) if s.strip()]
        if len(sentences) > 1:
            return sentences
    return cleaned


def _suggest_fridge_category(categories_text: str, name: str) -> str:
    text = f"{categories_text} {name}".lower()
    if any(k in text for k in ["milk", "cheese", "butter", "yogurt", "curd", "dairy", "paneer", "cream"]):
        return "Dairy Products"
    if any(k in text for k in ["egg"]):
        return "Eggs"
    if any(k in text for k in ["chicken", "meat", "beef", "fish", "pork", "tuna", "salmon"]):
        return "Meat"
    if any(k in text for k in ["vegetable", "tomato", "spinach", "onion", "potato", "carrot", "pea"]):
        return "Vegetables"
    if any(k in text for k in ["fruit", "apple", "banana", "berry", "mango", "orange", "juice"]):
        return "Fruits"
    if any(k in text for k in ["oat", "rice", "bread", "pasta", "noodle", "flour", "cereal", "grain", "wheat", "biscuit"]):
        return "Grains"
    if any(k in text for k in ["spice", "masala", "pepper", "salt", "turmeric", "cumin", "sauce", "seasoning"]):
        return "Spices"
    return "Others"


# ==================== UNSPLASH (OPTIONAL IMAGE FALLBACK) ====================

async def fetch_unsplash_food_image(query: str) -> UnsplashImageResponse:
    """Fetch a single food photo from Unsplash if UNSPLASH_ACCESS_KEY is configured."""
    access_key = get_unsplash_key()
    if not access_key:
        return UnsplashImageResponse(
            configured=False,
            query=query,
            image_url=None,
            attribution=None,
            message="Unsplash access key is not configured. Existing recipe images are used.",
        )

    url = "https://api.unsplash.com/search/photos"
    params = {
        "query": f"{query} food dish",
        "per_page": 1,
        "orientation": "landscape",
        "content_filter": "high",
    }
    headers = {
        "Authorization": f"Client-ID {access_key}",
        "Accept-Version": "v1",
    }

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params=params, headers=headers)
            if resp.status_code == 401:
                raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Invalid Unsplash API access key.")
            resp.raise_for_status()
            data = resp.json()
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Unable to reach Unsplash image service: {exc}",
        ) from exc

    results = data.get("results") or []
    if not results:
        return UnsplashImageResponse(
            configured=True,
            query=query,
            image_url=None,
            attribution=None,
            message="No matching Unsplash food photo found.",
        )

    photo = results[0]
    user = photo.get("user") or {}
    photographer_name = user.get("name") or "Unsplash Photographer"
    profile_link = (user.get("links") or {}).get("html") or "https://unsplash.com"
    utm = "utm_source=FridgeChef&utm_medium=referral"
    sep = "&" if "?" in profile_link else "?"

    # Trigger Unsplash download tracking endpoint if available (API guideline requirement).
    download_loc = (photo.get("links") or {}).get("download_location")
    if download_loc:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                await client.get(download_loc, headers=headers)
        except httpx.HTTPError:
            pass

    return UnsplashImageResponse(
        configured=True,
        query=query,
        image_url=(photo.get("urls") or {}).get("regular"),
        attribution=ImageAttribution(
            provider="Unsplash",
            photographer_name=photographer_name,
            photographer_url=f"{profile_link}{sep}{utm}",
            unsplash_url=f"https://unsplash.com/?{utm}",
        ),
        message="Image fetched from Unsplash.",
    )


async def _fallback_image_if_missing(
    current_image: Optional[str],
    recipe_title: str,
) -> tuple[Optional[str], Optional[ImageAttribution]]:
    """Keep existing recipe images when available; use Unsplash only when missing."""
    if current_image and str(current_image).strip():
        return str(current_image).strip(), None

    if not get_unsplash_key():
        return None, None

    try:
        unsplash = await fetch_unsplash_food_image(recipe_title)
        if unsplash.image_url:
            return unsplash.image_url, unsplash.attribution
    except HTTPException:
        return None, None
    return None, None


# ==================== THEMEALDB INTEGRATION ====================

async def _normalize_themealdb_meal(meal: dict[str, Any]) -> NormalizedRecipe:
    meal_id = str(meal.get("idMeal", ""))
    name = (meal.get("strMeal") or "Untitled Meal").strip()

    ingredients: list[RecipeIngredientItem] = []
    for idx in range(1, 21):
        ing_name = (meal.get(f"strIngredient{idx}") or "").strip()
        measure = (meal.get(f"strMeasure{idx}") or "").strip()
        if ing_name:
            ingredients.append(RecipeIngredientItem(name=ing_name, amount=measure or "to taste"))

    categories: list[str] = []
    if meal.get("strCategory"):
        categories.append(str(meal["strCategory"]).strip())
    if meal.get("strArea"):
        categories.append(str(meal["strArea"]).strip())
    if meal.get("strTags"):
        for tag in str(meal["strTags"]).split(","):
            t = tag.strip()
            if t and t not in categories and len(categories) < 4:
                categories.append(t)

    instructions = _split_instructions(meal.get("strInstructions"))
    image_url, attribution = await _fallback_image_if_missing(meal.get("strMealThumb"), name)

    area = (meal.get("strArea") or "").strip()
    cat = (meal.get("strCategory") or "").strip()
    desc_parts = [p for p in [area, cat] if p]
    description = f"{' · '.join(desc_parts)} dish sourced from TheMealDB." if desc_parts else "Recipe sourced from TheMealDB."

    return NormalizedRecipe(
        id=f"themealdb:{meal_id}",
        external_id=meal_id,
        source="themealdb",
        name=name,
        image=image_url,
        image_attribution=attribution,
        categories=categories or ["TheMealDB"],
        area=area or None,
        prep_time=10,
        cook_time=25,
        servings=2,
        difficulty="Medium" if len(ingredients) > 8 else "Easy",
        estimated_cost=None,
        description=description,
        ingredients=ingredients,
        instructions=instructions,
        source_url=meal.get("strSource") or None,
        youtube_url=meal.get("strYoutube") or None,
    )


async def search_themealdb(query: str) -> RecipeListResponse:
    key = get_themealdb_key()
    url = f"https://www.themealdb.com/api/json/v1/{key}/search.php"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params={"s": query.strip()})
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch recipes from TheMealDB: {exc}",
        ) from exc

    meals = data.get("meals") or []
    recipes = [await _normalize_themealdb_meal(m) for m in meals[:18]]
    return RecipeListResponse(
        source="themealdb",
        configured=True,
        message=f"Found {len(recipes)} recipe(s) from TheMealDB." if recipes else "No matching recipes found on TheMealDB.",
        recipes=recipes,
    )


async def get_themealdb_random() -> NormalizedRecipe:
    key = get_themealdb_key()
    url = f"https://www.themealdb.com/api/json/v1/{key}/random.php"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch random recipe from TheMealDB: {exc}",
        ) from exc

    meals = data.get("meals") or []
    if not meals:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="TheMealDB returned no random meal.")
    return await _normalize_themealdb_meal(meals[0])


async def get_themealdb_by_id(meal_id: str) -> NormalizedRecipe:
    key = get_themealdb_key()
    url = f"https://www.themealdb.com/api/json/v1/{key}/lookup.php"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params={"i": meal_id.strip()})
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to lookup recipe {meal_id} from TheMealDB: {exc}",
        ) from exc

    meals = data.get("meals") or []
    if not meals:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Recipe '{meal_id}' not found on TheMealDB.")
    return await _normalize_themealdb_meal(meals[0])


# ==================== SPOONACULAR INTEGRATION (OPTIONAL) ====================

def _extract_spoonacular_nutrition(nutrition_obj: Optional[dict[str, Any]], summary_html: Optional[str] = None) -> Optional[NutritionInfo]:
    if not nutrition_obj:
        if summary_html:
            return NutritionInfo(summary=_strip_html(summary_html))
        return None

    nutrients = nutrition_obj.get("nutrients") or []
    lookup: dict[str, str] = {}
    for item in nutrients:
        n_name = str(item.get("name", "")).lower()
        amount = item.get("amount")
        unit = item.get("unit", "")
        if amount is not None:
            lookup[n_name] = f"{round(float(amount), 1)} {unit}".strip()

    return NutritionInfo(
        calories=lookup.get("calories"),
        protein=lookup.get("protein"),
        carbs=lookup.get("carbohydrates"),
        fat=lookup.get("fat"),
        fiber=lookup.get("fiber"),
        sugar=lookup.get("sugar"),
        summary=_strip_html(summary_html) if summary_html else None,
    )


def _extract_spoonacular_instructions(info: dict[str, Any]) -> list[str]:
    analyzed = info.get("analyzedInstructions") or []
    steps: list[str] = []
    for block in analyzed:
        for step in block.get("steps") or []:
            text = (step.get("step") or "").strip()
            if text:
                steps.append(text)
    if steps:
        return steps
    return _split_instructions(info.get("instructions"))


def _handle_spoonacular_http_error(resp: httpx.Response) -> None:
    if resp.status_code == 401:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Spoonacular API key is invalid or unauthorized.")
    if resp.status_code == 402:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Spoonacular daily API quota reached.")
    if resp.status_code == 404:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Spoonacular recipe not found.")
    if resp.status_code >= 400:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Spoonacular API returned HTTP {resp.status_code}.",
        )


async def search_spoonacular_by_ingredients(ingredient_names: list[str], number: int = 8) -> RecipeListResponse:
    api_key = get_spoonacular_key()
    if not api_key:
        return RecipeListResponse(
            source="spoonacular",
            configured=False,
            message=(
                "Spoonacular API key is not configured. Add SPOONACULAR_API_KEY in backend/.env "
                "to match recipes using your fridge inventory and view nutrition data. "
                "Curated recipes and TheMealDB continue working normally."
            ),
            recipes=[],
        )

    cleaned = [name.strip() for name in ingredient_names if name and name.strip()]
    if not cleaned:
        return RecipeListResponse(
            source="spoonacular",
            configured=True,
            message="Your fridge has no active ingredients yet. Add ingredients in My Fridge to match Spoonacular recipes.",
            recipes=[],
        )

    find_url = "https://api.spoonacular.com/recipes/findByIngredients"
    bulk_url = "https://api.spoonacular.com/recipes/informationBulk"

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            find_resp = await client.get(
                find_url,
                params={
                    "ingredients": ",".join(cleaned[:15]),
                    "number": max(1, min(number, 12)),
                    "ranking": 1,
                    "ignorePantry": "true",
                    "apiKey": api_key,
                },
            )
            _handle_spoonacular_http_error(find_resp)
            matches = find_resp.json() or []

            if not matches:
                return RecipeListResponse(
                    source="spoonacular",
                    configured=True,
                    message="No Spoonacular recipes matched your current ingredients.",
                    recipes=[],
                )

            ids_str = ",".join(str(m["id"]) for m in matches if m.get("id"))
            bulk_map: dict[int, dict[str, Any]] = {}
            if ids_str:
                try:
                    bulk_resp = await client.get(
                        bulk_url,
                        params={
                            "ids": ids_str,
                            "includeNutrition": "true",
                            "apiKey": api_key,
                        },
                    )
                    if bulk_resp.status_code == 200:
                        for item in bulk_resp.json() or []:
                            if item.get("id"):
                                bulk_map[int(item["id"])] = item
                except httpx.HTTPError:
                    # Keep findByIngredients results even if bulk nutrition lookup fails.
                    bulk_map = {}
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to connect to Spoonacular API: {exc}",
        ) from exc

    recipes: list[NormalizedRecipe] = []
    for match in matches:
        rid = int(match["id"])
        info = bulk_map.get(rid, {})
        title = (info.get("title") or match.get("title") or "Spoonacular Recipe").strip()
        raw_img = info.get("image") or match.get("image")
        image_url, attribution = await _fallback_image_if_missing(raw_img, title)

        used_list = [u.get("name", "").strip() for u in (match.get("usedIngredients") or []) if u.get("name")]
        missed_list = [m.get("name", "").strip() for m in (match.get("missedIngredients") or []) if m.get("name")]

        ext_ingredients: list[RecipeIngredientItem] = []
        if info.get("extendedIngredients"):
            for ing in info["extendedIngredients"]:
                amt = f"{ing.get('amount', '')} {ing.get('unit', '')}".strip()
                ext_ingredients.append(
                    RecipeIngredientItem(name=ing.get("nameClean") or ing.get("name") or "Ingredient", amount=amt or ing.get("original", ""))
                )
        else:
            for u in match.get("usedIngredients") or []:
                ext_ingredients.append(RecipeIngredientItem(name=u.get("name", ""), amount=u.get("original", "")))
            for m in match.get("missedIngredients") or []:
                ext_ingredients.append(RecipeIngredientItem(name=m.get("name", ""), amount=m.get("original", "")))

        ready_mins = int(info.get("readyInMinutes") or 25)
        categories = [str(c).title() for c in (info.get("dishTypes") or [])[:3]]
        if info.get("vegetarian") and "Vegetarian" not in categories:
            categories.append("Vegetarian")

        recipes.append(
            NormalizedRecipe(
                id=f"spoonacular:{rid}",
                external_id=str(rid),
                source="spoonacular",
                name=title,
                image=image_url,
                image_attribution=attribution,
                categories=categories or ["Spoonacular Match"],
                prep_time=max(5, ready_mins // 3),
                cook_time=max(5, ready_mins - max(5, ready_mins // 3)),
                servings=int(info.get("servings") or 2),
                difficulty="Medium" if len(ext_ingredients) > 8 else "Easy",
                estimated_cost=None,
                description=_strip_html(info.get("summary"))[:220] or "Matched with your available fridge ingredients via Spoonacular.",
                ingredients=ext_ingredients,
                instructions=_extract_spoonacular_instructions(info),
                used_ingredients=used_list,
                missed_ingredients=missed_list,
                used_ingredient_count=int(match.get("usedIngredientCount") or len(used_list)),
                missed_ingredient_count=int(match.get("missedIngredientCount") or len(missed_list)),
                nutrition=_extract_spoonacular_nutrition(info.get("nutrition"), info.get("summary")),
                source_url=info.get("sourceUrl") or None,
            )
        )

    return RecipeListResponse(
        source="spoonacular",
        configured=True,
        message=f"Matched {len(recipes)} Spoonacular recipe(s) using your fridge ingredients.",
        recipes=recipes,
    )


async def get_spoonacular_recipe_detail(recipe_id: int) -> NormalizedRecipe:
    api_key = get_spoonacular_key()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Spoonacular API key is not configured on the backend.",
        )

    url = f"https://api.spoonacular.com/recipes/{recipe_id}/information"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, params={"includeNutrition": "true", "apiKey": api_key})
            _handle_spoonacular_http_error(resp)
            info = resp.json()
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch Spoonacular recipe details: {exc}",
        ) from exc

    title = (info.get("title") or f"Recipe #{recipe_id}").strip()
    image_url, attribution = await _fallback_image_if_missing(info.get("image"), title)
    ext_ingredients = [
        RecipeIngredientItem(
            name=ing.get("nameClean") or ing.get("name") or "Ingredient",
            amount=f"{ing.get('amount', '')} {ing.get('unit', '')}".strip() or ing.get("original", ""),
        )
        for ing in (info.get("extendedIngredients") or [])
    ]
    ready_mins = int(info.get("readyInMinutes") or 25)
    categories = [str(c).title() for c in (info.get("dishTypes") or [])[:3]]
    if info.get("vegetarian") and "Vegetarian" not in categories:
        categories.append("Vegetarian")

    return NormalizedRecipe(
        id=f"spoonacular:{recipe_id}",
        external_id=str(recipe_id),
        source="spoonacular",
        name=title,
        image=image_url,
        image_attribution=attribution,
        categories=categories or ["Spoonacular"],
        prep_time=max(5, ready_mins // 3),
        cook_time=max(5, ready_mins - max(5, ready_mins // 3)),
        servings=int(info.get("servings") or 2),
        difficulty="Medium" if len(ext_ingredients) > 8 else "Easy",
        description=_strip_html(info.get("summary"))[:240] or "Spoonacular recipe details with nutrition breakdown.",
        ingredients=ext_ingredients,
        instructions=_extract_spoonacular_instructions(info),
        nutrition=_extract_spoonacular_nutrition(info.get("nutrition"), info.get("summary")),
        source_url=info.get("sourceUrl") or None,
    )


# ==================== OPEN FOOD FACTS INTEGRATION (PUBLIC API) ====================

def _format_nutriments(nutriments: dict[str, Any]) -> NutritionInfo:
    def fmt(key: str, unit: str) -> Optional[str]:
        val = nutriments.get(key)
        if val is None or val == "":
            return None
        try:
            return f"{round(float(val), 1)} {unit}"
        except (TypeError, ValueError):
            return None

    return NutritionInfo(
        calories=fmt("energy-kcal_100g", "kcal"),
        protein=fmt("proteins_100g", "g"),
        carbs=fmt("carbohydrates_100g", "g"),
        fat=fmt("fat_100g", "g"),
        fiber=fmt("fiber_100g", "g"),
        sugar=fmt("sugars_100g", "g"),
    )


def _to_clean_str(val: Any, strip_lang_prefix: bool = False) -> str:
    """Convert Open Food Facts string or tag list into a clean comma-separated string."""
    if not val:
        return ""
    if isinstance(val, list):
        parts = []
        for item in val:
            s = str(item).strip()
            if strip_lang_prefix:
                s = re.sub(r"^[a-z]{2}:", "", s)
            if s:
                parts.append(s)
        return ", ".join(parts)
    text = str(val).strip()
    if strip_lang_prefix:
        text = re.sub(r"\b[a-z]{2}:", "", text)
    return text


def _normalize_off_product(raw: dict[str, Any], fallback_code: str = "") -> FoodProduct:
    name = (raw.get("product_name") or raw.get("product_name_en") or raw.get("generic_name") or "Packaged Food Product").strip()
    brands = _to_clean_str(raw.get("brands"), strip_lang_prefix=True)
    categories = _to_clean_str(raw.get("categories"), strip_lang_prefix=True)
    barcode = str(raw.get("code") or fallback_code or "").strip()

    nova_raw = raw.get("nova_group")
    try:
        nova_group = int(nova_raw) if nova_raw is not None else None
    except (TypeError, ValueError):
        nova_group = None

    nutriscore = (raw.get("nutriscore_grade") or raw.get("nutrition_grades") or "").strip().upper() or None
    if nutriscore and len(nutriscore) > 2:
        nutriscore = None

    return FoodProduct(
        barcode=barcode,
        name=name,
        brands=brands,
        categories=categories,
        suggested_fridge_category=_suggest_fridge_category(categories, name),
        quantity_text=(raw.get("quantity") or "").strip(),
        image=raw.get("image_front_url") or raw.get("image_url") or None,
        ingredients_text=(raw.get("ingredients_text_en") or raw.get("ingredients_text") or "").strip(),
        allergens=_to_clean_str(raw.get("allergens"), strip_lang_prefix=True),
        nutriscore_grade=nutriscore,
        nova_group=nova_group,
        nutrition_per_100g=_format_nutriments(raw.get("nutriments") or {}),
    )


async def search_open_food_facts(query: str, page_size: int = 8) -> FoodSearchResponse:
    fields = "code,product_name,product_name_en,generic_name,brands,categories,quantity,image_front_url,image_url,ingredients_text,ingredients_text_en,allergens,nutriscore_grade,nutrition_grades,nova_group,nutriments"
    clamped_size = max(1, min(page_size, 20))
    raw_products: list[dict[str, Any]] = []
    last_exc: Optional[Exception] = None

    # Prefer the fast Search-a-licious API; fall back to legacy cgi/search.pl if needed.
    search_endpoints = [
        (
            "https://search.openfoodfacts.org/search",
            {"q": query.strip(), "page_size": clamped_size, "fields": fields},
            "hits",
        ),
        (
            "https://world.openfoodfacts.org/cgi/search.pl",
            {
                "search_terms": query.strip(),
                "search_simple": 1,
                "action": "process",
                "json": 1,
                "page_size": clamped_size,
                "fields": fields,
            },
            "products",
        ),
    ]

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        for url, params, list_key in search_endpoints:
            try:
                resp = await client.get(url, params=params, headers={"User-Agent": OFF_USER_AGENT})
                resp.raise_for_status()
                data = resp.json()
                raw_products = data.get(list_key) or []
                last_exc = None
                break
            except httpx.HTTPError as exc:
                last_exc = exc

    if last_exc is not None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to search Open Food Facts ({type(last_exc).__name__}): {last_exc}",
        ) from last_exc

    products = [_normalize_off_product(p) for p in raw_products if (p.get("product_name") or p.get("product_name_en"))]
    return FoodSearchResponse(query=query.strip(), count=len(products), products=products)


async def lookup_open_food_facts_barcode(barcode: str) -> FoodProduct:
    cleaned = barcode.strip()
    if not re.fullmatch(r"\d{8,14}", cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Barcode must be an 8 to 14 digit numeric code (EAN/UPC).",
        )

    url = f"https://world.openfoodfacts.org/api/v2/product/{cleaned}.json"
    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            resp = await client.get(url, headers={"User-Agent": OFF_USER_AGENT})
            if resp.status_code == 404:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No product found for barcode {cleaned}.")
            resp.raise_for_status()
            data = resp.json()
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to lookup barcode on Open Food Facts: {exc}",
        ) from exc

    if data.get("status") != 1 or not data.get("product"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No product found for barcode {cleaned}.")

    return _normalize_off_product(data["product"], fallback_code=cleaned)
