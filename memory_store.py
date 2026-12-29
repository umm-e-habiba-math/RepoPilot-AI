"""Optional MongoDB Atlas persistence with graceful fallback to session state."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pymongo import MongoClient
from pymongo.errors import PyMongoError


class MemoryStore:
    """Manages user preferences and analyzed repository history in MongoDB Atlas or session fallback."""

    def __init__(self, mongo_uri: Optional[str] = None, db_name: str = "repopilot_ai") -> None:
        self.db_name = db_name
        self.connected = False
        self.warning_message: Optional[str] = None
        self._client: Optional[MongoClient] = None
        self._db: Any = None

        if mongo_uri and mongo_uri.strip():
            self._connect(mongo_uri.strip())

    def _connect(self, uri: str) -> None:
        try:
            client = MongoClient(
                uri,
                serverSelectionTimeoutMS=4000,
                connectTimeoutMS=4000,
                socketTimeoutMS=5000,
            )
            client.admin.command("ping")
            self._client = client
            self._db = client[self.db_name]
            self.connected = True
            self.warning_message = None
        except (PyMongoError, Exception):
            self.connected = False
            self._client = None
            self._db = None
            self.warning_message = (
                "Could not connect to MongoDB Atlas. Falling back to in-session memory."
            )

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
            self._db = None
            self.connected = False

    def save_preferences(
        self,
        session_fallback: dict[str, Any],
        explanation_level: str,
        answer_language: str,
    ) -> None:
        """Persist user preferences in MongoDB (upsert) and always sync session state."""
        prefs = {
            "explanation_level": explanation_level,
            "answer_language": answer_language,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        session_fallback["preferences"] = prefs

        if self.connected and self._db is not None:
            try:
                self._db["preferences"].update_one(
                    {"profile_id": "default_user"},
                    {"$set": {**prefs, "profile_id": "default_user"}},
                    upsert=True,
                )
            except PyMongoError:
                self.connected = False
                self.warning_message = (
                    "MongoDB write failed. Preferences kept in session memory."
                )

    def load_preferences(self, session_fallback: dict[str, Any]) -> dict[str, str]:
        """Load user preferences from MongoDB if connected, else from session state."""
        default_prefs = session_fallback.get(
            "preferences",
            {"explanation_level": "Intermediate", "answer_language": "English"},
        )
        if self.connected and self._db is not None:
            try:
                doc = self._db["preferences"].find_one(
                    {"profile_id": "default_user"}, {"_id": 0}
                )
                if doc:
                    loaded = {
                        "explanation_level": doc.get("explanation_level", "Intermediate"),
                        "answer_language": doc.get("answer_language", "English"),
                    }
                    session_fallback["preferences"] = loaded
                    return loaded
            except PyMongoError:
                self.connected = False
                self.warning_message = (
                    "MongoDB read failed. Using session preferences."
                )
        return {
            "explanation_level": default_prefs.get("explanation_level", "Intermediate"),
            "answer_language": default_prefs.get("answer_language", "English"),
        }

    def upsert_repository_analysis(
        self,
        session_fallback: dict[str, Any],
        repo_url: str,
        full_name: str,
        summary: str,
    ) -> None:
        """Update an existing repository record by normalized URL instead of duplicating."""
        normalized_url = repo_url.strip().rstrip("/")
        record = {
            "url": normalized_url,
            "full_name": full_name,
            "summary": summary,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

        saved_list: list[dict[str, Any]] = session_fallback.setdefault("saved_repos", [])
        updated_local = False
        for idx, existing in enumerate(saved_list):
            if existing.get("url", "").rstrip("/") == normalized_url:
                saved_list[idx] = record
                updated_local = True
                break
        if not updated_local:
            saved_list.insert(0, record)

        if self.connected and self._db is not None:
            try:
                self._db["analyzed_repositories"].update_one(
                    {"url": normalized_url},
                    {"$set": record},
                    upsert=True,
                )
            except PyMongoError:
                self.connected = False
                self.warning_message = (
                    "MongoDB upsert failed. Analysis saved in session memory."
                )

    def list_saved_repositories(
        self, session_fallback: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Retrieve all saved repository analyses sorted newest first."""
        if self.connected and self._db is not None:
            try:
                cursor = self._db["analyzed_repositories"].find({}, {"_id": 0}).sort(
                    "timestamp", -1
                )
                docs = list(cursor)
                session_fallback["saved_repos"] = docs
                return docs
            except PyMongoError:
                self.connected = False
                self.warning_message = (
                    "MongoDB read failed. Displaying session-stored history."
                )
        return list(session_fallback.get("saved_repos", []))

    def delete_repository_analysis(
        self, session_fallback: dict[str, Any], repo_url: str
    ) -> None:
        """Delete a single saved repository record by URL."""
        normalized_url = repo_url.strip().rstrip("/")
        saved_list: list[dict[str, Any]] = session_fallback.setdefault("saved_repos", [])
        session_fallback["saved_repos"] = [
            item for item in saved_list if item.get("url", "").rstrip("/") != normalized_url
        ]

        if self.connected and self._db is not None:
            try:
                self._db["analyzed_repositories"].delete_one({"url": normalized_url})
            except PyMongoError:
                self.connected = False
                self.warning_message = "MongoDB delete failed; removed from session."

    def clear_all_saved_data(self, session_fallback: dict[str, Any]) -> None:
        """Delete all stored repository records and preferences."""
        session_fallback["saved_repos"] = []
        session_fallback["preferences"] = {
            "explanation_level": "Intermediate",
            "answer_language": "English",
        }
        if self.connected and self._db is not None:
            try:
                self._db["analyzed_repositories"].delete_many({})
                self._db["preferences"].delete_many({})
            except PyMongoError:
                self.connected = False
                self.warning_message = "MongoDB clear failed; cleared session storage."
