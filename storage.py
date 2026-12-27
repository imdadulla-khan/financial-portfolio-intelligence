"""MongoDB storage for users and named portfolios."""
from __future__ import annotations

import hashlib
import os
import secrets
from datetime import datetime

import streamlit as st
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _uri() -> str:
    try:
        uri = st.secrets["MONGODB_URI"] if "MONGODB_URI" in st.secrets else ""
    except Exception:
        uri = ""
    if not uri:
        uri = os.getenv("MONGODB_URI", "")
    if not uri:
        return ""
    if "<password>" in uri:
        try:
            pwd = st.secrets["MONGODB_PASSWORD"] if "MONGODB_PASSWORD" in st.secrets else ""
        except Exception:
            pwd = ""
        if not pwd:
            pwd = os.getenv("MONGODB_PASSWORD", "")
        if pwd:
            uri = uri.replace("<password>", pwd)
    return uri


@st.cache_resource(show_spinner=False)
def _client() -> MongoClient:
    uri = _uri()
    if not uri:
        raise RuntimeError("MONGODB_URI is not configured.")
    return MongoClient(uri, serverSelectionTimeoutMS=8000)


def _db():
    return _client()["portfolio_analytics"]


def _users():
    col = _db()["users"]
    col.create_index("username", unique=True)
    return col


def _portfolios():
    col = _db()["portfolios"]
    col.create_index("username", unique=True)
    return col


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000).hex()


def ping() -> tuple[bool, str]:
    try:
        _client().admin.command("ping")
        return True, "ok"
    except Exception as e:
        return False, str(e)


def create_user(username: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    salt = secrets.token_bytes(16)
    try:
        _users().insert_one({
            "username": username,
            "password_hash": _hash(password, salt),
            "salt": salt.hex(),
            "created_at": datetime.utcnow(),
        })
        return True, "Account created — you can log in now."
    except DuplicateKeyError:
        return False, "Username already exists."
    except Exception as e:
        return False, f"Database error: {e}"


def verify_user(username: str, password: str) -> bool:
    username = username.strip()
    try:
        doc = _users().find_one({"username": username})
    except Exception:
        return False
    if not doc:
        return False
    return _hash(password, bytes.fromhex(doc["salt"])) == doc["password_hash"]


# --------------------------------------------------------------------------
# Legacy single-portfolio helpers (kept for migration)
# --------------------------------------------------------------------------
def save_portfolio(username: str, holdings: list[dict], settings: dict) -> tuple[bool, str]:
    try:
        _portfolios().update_one(
            {"username": username},
            {"$set": {
                "holdings": holdings,
                "settings": settings,
                "updated_at": datetime.utcnow(),
            }},
            upsert=True,
        )
        return True, f"Saved {len(holdings)} holdings."
    except Exception as e:
        return False, f"Save failed: {e}"


def load_portfolio(username: str) -> dict | None:
    try:
        return _portfolios().find_one({"username": username}, {"_id": 0})
    except Exception:
        return None


# --------------------------------------------------------------------------
# Named portfolios
# --------------------------------------------------------------------------
def list_portfolio_names(username: str) -> list[str]:
    try:
        doc = _portfolios().find_one(
            {"username": username}, {"portfolios.name": 1, "_id": 0}
        )
    except Exception:
        return []
    if not doc:
        return []
    return [p["name"] for p in doc.get("portfolios", []) if p.get("name")]


def load_named_portfolio(username: str, name: str) -> dict | None:
    try:
        doc = _portfolios().find_one(
            {"username": username, "portfolios.name": name},
            {"portfolios.$": 1, "_id": 0},
        )
    except Exception:
        return None
    if doc and doc.get("portfolios"):
        return doc["portfolios"][0]
    return None


def save_named_portfolio(
    username: str, name: str, holdings: list[dict], settings: dict
) -> tuple[bool, str]:
    col = _portfolios()
    now = datetime.utcnow()
    try:
        existing = col.find_one(
            {"username": username, "portfolios.name": name}, {"_id": 1}
        )
        if existing:
            col.update_one(
                {"username": username, "portfolios.name": name},
                {"$set": {
                    "portfolios.$.holdings": holdings,
                    "portfolios.$.settings": settings,
                    "portfolios.$.updated_at": now,
                }},
            )
        else:
            col.update_one(
                {"username": username},
                {"$push": {"portfolios": {
                    "name": name,
                    "holdings": holdings,
                    "settings": settings,
                    "updated_at": now,
                }}},
                upsert=True,
            )
        return True, f"Saved '{name}' ({len(holdings)} holdings)."
    except Exception as e:
        return False, f"Save failed: {e}"