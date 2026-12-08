"""Automated tests for FridgeChef FastAPI backend (CRUD + External APIs + Error Handling)."""

import os
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Use a separate test SQLite database file so user data is untouched.
TEST_DB_URL = "sqlite:///./test_fridgechef.db"
os.environ["DATABASE_URL"] = TEST_DB_URL

from database import Base, get_db  # noqa: E402
from main import app  # noqa: E402

engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
Base.metadata.drop_all(bind=engine)
Base.metadata.create_all(bind=engine)

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "sqlite"


def test_ingredients_crud_lifecycle():
    # 1. CREATE (POST /ingredients)
    create_payload = {
        "name": "Baby Spinach",
        "category": "Vegetables",
        "quantity": 250,
        "unit": "g",
        "expiry_date": "2026-12-20",
    }
    create_res = client.post("/ingredients", json=create_payload)
    assert create_res.status_code == 201
    created = create_res.json()
    ing_id = created["id"]
    assert created["name"] == "Baby Spinach"
    assert created["category"] == "Vegetables"
    assert created["quantity"] == 250
    assert created["expiry_date"] == "2026-12-20"

    # 2. READ ALL (GET /ingredients)
    list_res = client.get("/ingredients")
    assert list_res.status_code == 200
    items = list_res.json()
    assert any(item["id"] == ing_id for item in items)

    # 3. READ ONE (GET /ingredients/{id})
    one_res = client.get(f"/ingredients/{ing_id}")
    assert one_res.status_code == 200
    assert one_res.json()["name"] == "Baby Spinach"

    # 4. UPDATE (PUT /ingredients/{id})
    update_res = client.put(
        f"/ingredients/{ing_id}",
        json={"quantity": 400, "expiry_date": "2026-12-24"},
    )
    assert update_res.status_code == 200
    updated = update_res.json()
    assert updated["quantity"] == 400
    assert updated["expiry_date"] == "2026-12-24"

    # 5. DELETE (DELETE /ingredients/{id})
    del_res = client.delete(f"/ingredients/{ing_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_id"] == ing_id

    # Verify deleted
    missing_res = client.get(f"/ingredients/{ing_id}")
    assert missing_res.status_code == 404


def test_ingredient_validation_errors():
    # Invalid date & non-positive quantity should return 422
    bad_res = client.post(
        "/ingredients",
        json={
            "name": "A",
            "category": "Vegetables",
            "quantity": -5,
            "expiry_date": "not-a-date",
        },
    )
    assert bad_res.status_code == 422


def test_spoonacular_unconfigured_graceful_message(monkeypatch):
    monkeypatch.setenv("SPOONACULAR_API_KEY", "")
    res = client.get("/recipes/spoonacular/by-ingredients")
    assert res.status_code == 200
    body = res.json()
    assert body["configured"] is False
    assert "not configured" in body["message"].lower()


def test_openfoodfacts_invalid_barcode_error():
    res = client.get("/food-products/barcode/abc")
    assert res.status_code == 400


def test_themealdb_search_mocked():
    mock_payload = {
        "source": "themealdb",
        "configured": True,
        "message": "Found 1 recipe(s) from TheMealDB.",
        "recipes": [
            {
                "id": "themealdb:52772",
                "external_id": "52772",
                "source": "themealdb",
                "name": "Teriyaki Chicken Casserole",
                "image": "https://www.themealdb.com/images/media/meals/wvpsxx1468256321.jpg",
                "categories": ["Chicken", "Japanese"],
                "prep_time": 10,
                "cook_time": 25,
                "servings": 2,
                "difficulty": "Medium",
                "description": "Japanese · Chicken dish sourced from TheMealDB.",
                "ingredients": [{"name": "soy sauce", "amount": "3/4 cup"}],
                "instructions": ["Preheat oven and cook chicken."],
            }
        ],
    }
    with patch("main.search_themealdb", new=AsyncMock(return_value=mock_payload)):
        res = client.get("/recipes/themealdb/search?q=teriyaki")
        assert res.status_code == 200
        assert res.json()["recipes"][0]["name"] == "Teriyaki Chicken Casserole"
