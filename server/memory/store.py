"""SQLite/FTS5 fallback from PLAN M4: durable facts plus source-linked conversation episodes.

All queries are profile scoped. Only current facts and non-superseded episodes enter retrieval.
"""
from contextlib import contextmanager
import re
import sqlite3
import time
from pathlib import Path

from .learning import facts_from, forget_request

_STOP = set("a an the is are was were i me my you your we our it its to of in on at and or but for with do does did what where when how why that this have has about tell remember know please can could would".split())
_EXPAND = {
    "live": ("lives", "residence"), "living": ("lives", "residence"), "moved": ("lives", "residence"),
    "based": ("lives", "residence"), "location": ("lives", "residence"), "city": ("lives", "residence"),
    "job": ("occupation", "works"), "work": ("works", "occupation", "employer"),
    "favorite": ("likes", "preference"), "favourite": ("likes", "preference"), "prefer": ("likes", "preference"),
    "residence": ("live", "lives", "living", "based", "moved", "address"),
    "occupation": ("work", "works", "job"), "employer": ("work", "works", "employer"),
}


def query_terms(query: str) -> str:
    words = [w for w in re.findall(r"[\w]+", query.casefold()) if w not in _STOP and len(w) > 1][:24]
    expanded = list(dict.fromkeys(w for word in words for w in (word, *_EXPAND.get(word, ()))))
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in expanded)


class MemoryStore:
    def __init__(self, path: Path | str, user_id: str = "local-user"):
        self.path, self.user_id = Path(path), user_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS memory_episodes (
                    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL, created REAL NOT NULL, heard TEXT NOT NULL, said TEXT NOT NULL,
                    interrupted INTEGER NOT NULL, superseded INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(user_id, session_id, turn_id));
                CREATE TABLE IF NOT EXISTS memory_facts (
                    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, key TEXT NOT NULL, text TEXT NOT NULL,
                    created REAL NOT NULL, updated REAL NOT NULL,
                    episode_id INTEGER REFERENCES memory_episodes(id) ON DELETE CASCADE,
                    UNIQUE(user_id, key));
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_facts_fts USING fts5(text, key, content='memory_facts', content_rowid='id');
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_episodes_fts USING fts5(heard, content='memory_episodes', content_rowid='id');
                CREATE TRIGGER IF NOT EXISTS memory_fact_insert AFTER INSERT ON memory_facts BEGIN
                    INSERT INTO memory_facts_fts(rowid,text,key) VALUES(new.id,new.text,new.key); END;
                CREATE TRIGGER IF NOT EXISTS memory_fact_delete AFTER DELETE ON memory_facts BEGIN
                    INSERT INTO memory_facts_fts(memory_facts_fts,rowid,text,key) VALUES('delete',old.id,old.text,old.key); END;
                CREATE TRIGGER IF NOT EXISTS memory_fact_update AFTER UPDATE ON memory_facts BEGIN
                    INSERT INTO memory_facts_fts(memory_facts_fts,rowid,text,key) VALUES('delete',old.id,old.text,old.key);
                    INSERT INTO memory_facts_fts(rowid,text,key) VALUES(new.id,new.text,new.key); END;
                CREATE TRIGGER IF NOT EXISTS memory_episode_insert AFTER INSERT ON memory_episodes BEGIN
                    INSERT INTO memory_episodes_fts(rowid,heard) VALUES(new.id,new.heard); END;
                CREATE TRIGGER IF NOT EXISTS memory_episode_delete AFTER DELETE ON memory_episodes BEGIN
                    INSERT INTO memory_episodes_fts(memory_episodes_fts,rowid,heard) VALUES('delete',old.id,old.heard); END;
                CREATE INDEX IF NOT EXISTS memory_episode_profile ON memory_episodes(user_id,created);
                CREATE TABLE IF NOT EXISTS memory_sources (
                    user_id TEXT NOT NULL, key TEXT NOT NULL,
                    episode_id INTEGER NOT NULL REFERENCES memory_episodes(id) ON DELETE CASCADE,
                    PRIMARY KEY(user_id,key,episode_id));
            ''')
        self.path.chmod(0o600)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=0.05)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def record(self, session_id: str, turn_id: str, heard: str, said: str, interrupted: bool = False) -> None:
        if not heard.strip() or heard.startswith("("):
            return
        request = forget_request(heard)
        if request is not None:
            self.forget(request)
            return  # Never store forgetting requests as fresh memories.
        now = time.time()
        with self._connect() as db:
            result = db.execute("INSERT OR IGNORE INTO memory_episodes(user_id,session_id,turn_id,created,heard,said,interrupted) VALUES(?,?,?,?,?,?,?)",
                                (self.user_id, session_id, turn_id, now, heard[:12000], said[:12000], interrupted))
            if not result.rowcount:
                return
            for fact in facts_from(heard):
                db.execute("INSERT INTO memory_sources(user_id,key,episode_id) VALUES(?,?,?)", (self.user_id, fact.key, result.lastrowid))
                old = db.execute("SELECT episode_id,text FROM memory_facts WHERE user_id=? AND key=?", (self.user_id, fact.key)).fetchone()
                if old and old["episode_id"] and old["text"] != fact.text:
                    db.execute("UPDATE memory_episodes SET superseded=1 WHERE id=? AND user_id=?", (old["episode_id"], self.user_id))
                if fact.text is None:
                    db.execute("DELETE FROM memory_facts WHERE user_id=? AND key=?", (self.user_id, fact.key))
                    # Retraction itself is not a replacement fact for the model to misread as current.
                    db.execute("UPDATE memory_episodes SET superseded=1 WHERE id=?", (result.lastrowid,))
                else:
                    db.execute('''INSERT INTO memory_facts(user_id,key,text,created,updated,episode_id) VALUES(?,?,?,?,?,?)
                        ON CONFLICT(user_id,key) DO UPDATE SET text=excluded.text,updated=excluded.updated,episode_id=excluded.episode_id''',
                               (self.user_id, fact.key, fact.text, now, now, result.lastrowid))

    def search(self, query: str, limit: int = 6) -> dict:
        limit = max(0, min(limit, 20))
        terms = query_terms(query)
        with self._connect() as db:
            # A statement already in this session is less useful than a relevant fact from an earlier one, but
            # retaining timestamps lets the model use the latest correction when history contains the old value.
            facts = db.execute('''SELECT f.* FROM memory_facts_fts JOIN memory_facts f ON f.id=memory_facts_fts.rowid
                WHERE memory_facts_fts MATCH ? AND f.user_id=? ORDER BY bm25(memory_facts_fts),f.updated DESC LIMIT ?''',
                               (terms, self.user_id, limit)).fetchall() if terms and limit else []
            if not terms and limit:
                facts = db.execute("SELECT * FROM memory_facts WHERE user_id=? AND key='name' LIMIT ?", (self.user_id, limit)).fetchall()
            if re.search(r"\b(?:what do you (?:know|remember) about me|tell me (?:what you remember|about myself))\b", query, re.I):
                facts = db.execute("SELECT * FROM memory_facts WHERE user_id=? ORDER BY updated DESC LIMIT ?", (self.user_id, limit)).fetchall()
            remaining = limit - len(facts)
            episodes = db.execute('''SELECT e.* FROM memory_episodes_fts JOIN memory_episodes e ON e.id=memory_episodes_fts.rowid
                WHERE memory_episodes_fts MATCH ? AND e.user_id=? AND e.superseded=0
                AND NOT EXISTS(SELECT 1 FROM memory_facts f WHERE f.episode_id=e.id)
                ORDER BY bm25(memory_episodes_fts),e.created DESC LIMIT ?''',
                                  (terms, self.user_id, remaining)).fetchall() if terms and remaining else []
        return {"facts": [dict(row) for row in facts], "episodes": [dict(row) for row in episodes]}

    def list(self, kind="facts") -> list[dict]:
        table = self._table(kind)
        with self._connect() as db:
            return [dict(row) for row in db.execute(f"SELECT * FROM {table} WHERE user_id=? ORDER BY id", (self.user_id,))]

    @staticmethod
    def _table(kind):
        if kind not in {"facts", "episodes"}:
            raise ValueError("kind must be facts or episodes")
        return "memory_" + kind

    def delete(self, kind: str, identifier: int) -> bool:
        table = self._table(kind)
        with self._connect() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id=? AND user_id=?", (identifier, self.user_id)).fetchone()
            if not row:
                return False
            if kind == "facts" and row["episode_id"]:
                # Remove its source too, so deleted information cannot resurface through episodic retrieval.
                db.execute("DELETE FROM memory_episodes WHERE user_id=? AND id IN (SELECT episode_id FROM memory_sources WHERE user_id=? AND key=?)",
                           (self.user_id, self.user_id, row["key"]))
            else:
                db.execute(f"DELETE FROM {table} WHERE id=? AND user_id=?", (identifier, self.user_id))
            return True

    def forget(self, request: str) -> int:
        if request == "*":
            with self._connect() as db:
                count = db.execute("SELECT count(*) FROM memory_episodes WHERE user_id=?", (self.user_id,)).fetchone()[0]
                db.execute("DELETE FROM memory_episodes WHERE user_id=?", (self.user_id,))
                db.execute("DELETE FROM memory_facts WHERE user_id=?", (self.user_id,))
            return count
        # Deletion must cover every match, including superseded episodes, rather than the bounded recall page.
        # Resolve all IDs before deleting so source cascades cannot hide related records halfway through.
        terms = query_terms(request)
        with self._connect() as db:
            facts = {r[0] for r in db.execute("SELECT id FROM memory_facts WHERE user_id=? AND key=?", (self.user_id, request))}
            keys = {request}
            if terms:
                matches = db.execute('''SELECT f.id,f.key FROM memory_facts_fts JOIN memory_facts f
                    ON f.id=memory_facts_fts.rowid WHERE memory_facts_fts MATCH ? AND f.user_id=?''', (terms, self.user_id)).fetchall()
                facts.update(r["id"] for r in matches)
                keys.update(r["key"] for r in matches)
            episodes = {r[0] for key in keys for r in db.execute(
                "SELECT episode_id FROM memory_sources WHERE user_id=? AND key=?", (self.user_id, key))}
            if terms:
                episodes.update(r[0] for r in db.execute('''SELECT e.id FROM memory_episodes_fts JOIN memory_episodes e
                    ON e.id=memory_episodes_fts.rowid WHERE memory_episodes_fts MATCH ? AND e.user_id=?''', (terms, self.user_id)))
            for identifier in episodes:
                db.execute("DELETE FROM memory_episodes WHERE id=? AND user_id=?", (identifier, self.user_id))
            remaining = sum(db.execute("DELETE FROM memory_facts WHERE id=? AND user_id=?", (identifier, self.user_id)).rowcount
                            for identifier in facts)
            return len(episodes) + remaining

    def export(self) -> dict:
        return {"version": 1, "user_id": self.user_id, "facts": self.list(), "episodes": self.list("episodes")}
