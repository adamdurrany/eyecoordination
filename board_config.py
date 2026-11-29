"""Load and validate EyeComm's multi-page communication-board configuration."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parent / "communication_words.json"
MAX_ITEMS_PER_PAGE = 6

DEFAULT_PAGES = [
    {
        "id": "basic_needs",
        "title": "Basic Needs",
        "items": [
            {"label": "YES", "spoken_phrase": "Yes", "category": "Basic", "action": "speak"},
            {"label": "NO", "spoken_phrase": "No", "category": "Basic", "action": "speak"},
            {"label": "WATER", "spoken_phrase": "I would like some water", "category": "Needs", "action": "speak"},
            {"label": "HELP", "spoken_phrase": "Help, I need assistance", "category": "Emergency", "action": "speak"},
            {"label": "TIRED", "spoken_phrase": "I am tired", "category": "Physical", "action": "speak"},
            {"label": "CLEAR", "spoken_phrase": "", "category": "Controls", "action": "clear"},
        ],
    },
    {
        "id": "feelings",
        "title": "Feelings",
        "items": [
            {"label": "HAPPY", "spoken_phrase": "I feel happy", "category": "Emotions", "action": "speak"},
            {"label": "SAD", "spoken_phrase": "I feel sad", "category": "Emotions", "action": "speak"},
            {"label": "WORRIED", "spoken_phrase": "I feel worried", "category": "Emotions", "action": "speak"},
            {"label": "SCARED", "spoken_phrase": "I feel scared", "category": "Emotions", "action": "speak"},
            {"label": "ANGRY", "spoken_phrase": "I feel angry", "category": "Emotions", "action": "speak"},
            {"label": "COMFORT", "spoken_phrase": "Please comfort me", "category": "Emotions", "action": "speak"},
        ],
    },
    {
        "id": "health",
        "title": "Health",
        "items": [
            {"label": "PAIN", "spoken_phrase": "I am in pain", "category": "Physical", "action": "speak"},
            {"label": "HEADACHE", "spoken_phrase": "I have a headache", "category": "Physical", "action": "speak"},
            {"label": "STOMACH PAIN", "spoken_phrase": "I have stomach pain", "category": "Physical", "action": "speak"},
            {"label": "DIZZY", "spoken_phrase": "I feel dizzy", "category": "Physical", "action": "speak"},
            {"label": "MEDICINE", "spoken_phrase": "I need my medicine", "category": "Needs", "action": "speak"},
            {"label": "DOCTOR", "spoken_phrase": "I need to see a doctor", "category": "Needs", "action": "speak"},
        ],
    },
    {
        "id": "emergency",
        "title": "Emergency",
        "items": [
            {"label": "HELP", "spoken_phrase": "Help, I need immediate assistance", "category": "Emergency", "action": "speak"},
            {"label": "URGENT", "spoken_phrase": "This is urgent. Please come now", "category": "Emergency", "action": "speak"},
            {"label": "CALL CAREGIVER", "spoken_phrase": "Please call my caregiver now", "category": "Emergency", "action": "speak"},
            {"label": "FALLEN", "spoken_phrase": "I have fallen and need help", "category": "Emergency", "action": "speak"},
            {"label": "CANNOT BREATHE", "spoken_phrase": "I am having difficulty breathing", "category": "Emergency", "action": "speak"},
            {"label": "CHEST PAIN", "spoken_phrase": "I have chest pain. Please help me", "category": "Emergency", "action": "speak"},
        ],
    },
]


def _validate_item(item: Any) -> dict:
    if not isinstance(item, dict):
        raise ValueError("Each board item must be a JSON object.")
    label = str(item.get("label", "")).strip().upper()
    phrase = str(item.get("spoken_phrase", "")).strip()
    category = str(item.get("category", "General")).strip() or "General"
    action = str(item.get("action", "speak")).strip().lower()
    if not label:
        raise ValueError("Every communication button needs a label.")
    if len(label) > 18:
        raise ValueError(f"Button label is too long: {label}")
    if action not in {"speak", "clear"}:
        raise ValueError(f"Unsupported action '{action}' for {label}.")
    if action == "speak" and not phrase:
        raise ValueError(f"Button '{label}' needs a spoken_phrase.")
    if action == "clear":
        phrase = ""
    return {
        "label": label,
        "spoken_phrase": phrase,
        "category": category,
        "action": action,
    }


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "page"


def _validate_page(page: Any, index: int) -> dict:
    if not isinstance(page, dict):
        raise ValueError("Each communication page must be a JSON object.")
    title = str(page.get("title", "")).strip()
    if not title:
        raise ValueError("Every communication page needs a title.")
    if len(title) > 32:
        raise ValueError(f"Page title must be 32 characters or fewer: {title}")
    page_id = str(page.get("id") or _slugify(title)).strip() or f"page_{index + 1}"
    raw_items = page.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Page '{title}' must contain at least one button.")
    if len(raw_items) > MAX_ITEMS_PER_PAGE:
        raise ValueError(f"Page '{title}' supports up to {MAX_ITEMS_PER_PAGE} buttons.")
    items = [_validate_item(item) for item in raw_items]
    labels = [item["label"] for item in items]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Button labels on page '{title}' must be unique.")
    return {"id": page_id, "title": title, "items": items}


def _validate_pages(raw_pages: Any) -> list[dict]:
    if not isinstance(raw_pages, list) or not raw_pages:
        raise ValueError("The board configuration must contain a non-empty 'pages' list.")
    pages = [_validate_page(page, index) for index, page in enumerate(raw_pages)]
    ids = [page["id"] for page in pages]
    if len(ids) != len(set(ids)):
        raise ValueError("Communication page IDs must be unique.")
    return pages


def load_pages(path: Path | str = CONFIG_PATH) -> list[dict]:
    """Load page-based configuration; migrate the original one-page Phase 5 format."""
    config_path = Path(path)
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("pages"), list):
            return _validate_pages(payload["pages"])
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            legacy_items = [_validate_item(item) for item in payload["items"]]
            if not legacy_items or len(legacy_items) > MAX_ITEMS_PER_PAGE:
                raise ValueError("The original board must contain between 1 and 6 buttons.")
            first_page = {
                "id": "basic_needs",
                "title": "Basic Needs",
                "items": legacy_items,
            }
            migrated = _validate_pages([first_page] + DEFAULT_PAGES[1:])
            save_pages(migrated, config_path)
            print("EyeComm: migrated the original one-page board to the multi-page format.")
            return migrated
        raise ValueError("Board configuration must contain a 'pages' list.")
    except FileNotFoundError:
        pages = _validate_pages(DEFAULT_PAGES)
        save_pages(pages, config_path)
        return pages
    except Exception as exc:
        print(f"EyeComm board configuration warning: {exc}")
        print("Using the built-in default multi-page communication board.")
        return _validate_pages(DEFAULT_PAGES)


def save_pages(pages: list[dict], path: Path | str = CONFIG_PATH) -> None:
    """Validate and save all caregiver-managed communication pages."""
    validated = _validate_pages(pages)
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps({"version": 2, "pages": validated}, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


# Compatibility helpers for older scripts that still expect one flat board.
def load_board(path: Path | str = CONFIG_PATH) -> list[dict]:
    return load_pages(path)[0]["items"]


def save_board(items: list[dict], path: Path | str = CONFIG_PATH) -> None:
    pages = load_pages(path)
    pages[0]["items"] = items
    save_pages(pages, path)
