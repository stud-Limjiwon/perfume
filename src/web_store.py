"""웹 계정, 시험, 서버 보관 기록. 브라우저에는 서명 키를 전달하지 않는다."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
import uuid

from src.attention_detection import DetectionCriteria
from src.session_log import GENESIS, chain_link


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class StoreError(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail
        super().__init__(detail)


def password_digest(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), 200_000
    )
    return f"pbkdf2_sha256${salt}${digest.hex()}"


def public_user(row):
    return {key: row[key] for key in ("id", "username", "name", "role")}


class WebStore:
    """서버 SQLite 저장소. 한 이벤트의 순번/체인 갱신을 같은 트랜잭션으로 처리한다."""

    def __init__(self, directory: Path, secret: bytes | None = None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "perfume.sqlite3"
        if secret is None:
            supplied = os.environ.get("PERFUME_SERVER_SECRET")
            if supplied:
                if len(supplied.encode()) < 32:
                    raise ValueError(
                        "PERFUME_SERVER_SECRET는 32바이트 이상이어야 합니다."
                    )
                secret = supplied.encode()
            else:
                # Local development only; production uses an external secret store.
                key_file = self.directory / "server.key"
                try:
                    with key_file.open("xb") as file:
                        file.write(secrets.token_bytes(32))
                    try:
                        key_file.chmod(0o600)
                    except OSError:
                        pass
                except FileExistsError:
                    pass
                secret = key_file.read_bytes()
        if len(secret) < 32:
            raise ValueError("서버 서명 키는 32바이트 이상이어야 합니다.")
        self._secret = secret
        with self.connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('candidate','supervisor')),
                    password TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    digest TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id), expires REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exams (
                    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES users(id),
                    title TEXT NOT NULL, seconds INTEGER NOT NULL, mode TEXT NOT NULL,
                    code TEXT UNIQUE NOT NULL, accepting INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES users(id),
                    exam_id TEXT REFERENCES exams(id), title TEXT NOT NULL, mode TEXT NOT NULL,
                    seconds INTEGER NOT NULL, status TEXT NOT NULL, created REAL NOT NULL,
                    header TEXT NOT NULL, header_chain TEXT NOT NULL, head TEXT NOT NULL,
                    live TEXT NOT NULL DEFAULT '{}', footer TEXT, final_chain TEXT
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    attempt_id TEXT NOT NULL REFERENCES attempts(id), seq INTEGER NOT NULL,
                    payload TEXT NOT NULL, chain TEXT NOT NULL,
                    PRIMARY KEY(attempt_id, seq)
                );
                CREATE INDEX IF NOT EXISTS attempts_candidate ON attempts(candidate_id,created);
                CREATE INDEX IF NOT EXISTS attempts_exam ON attempts(exam_id,created);
            """)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=15)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    def register(self, username, name, password, role):
        user = {
            "id": uuid.uuid4().hex,
            "username": username.lower(),
            "name": name.strip(),
            "role": role,
        }
        if not user["name"]:
            raise StoreError(422, "이름을 입력하세요.")
        try:
            with self.connect() as con:
                con.execute(
                    "INSERT INTO users VALUES (?,?,?,?,?)",
                    (*user.values(), password_digest(password)),
                )
        except sqlite3.IntegrityError as exc:
            raise StoreError(409, "이미 사용 중인 아이디입니다.") from exc
        return user

    def login(self, username, password):
        with self.connect() as con:
            user = con.execute(
                "SELECT * FROM users WHERE username=?", (username.lower(),)
            ).fetchone()
            stored = (
                user["password"] if user else password_digest("invalid-user", "0" * 32)
            )
            valid = hmac.compare_digest(
                password_digest(password, stored.split("$")[1]), stored
            )
            if not user or not valid:
                raise StoreError(401, "아이디 또는 비밀번호가 맞지 않습니다.")
            token = secrets.token_urlsafe(32)
            con.execute("DELETE FROM auth_sessions WHERE expires<?", (time.time(),))
            con.execute(
                "INSERT INTO auth_sessions VALUES (?,?,?)",
                (
                    hashlib.sha256(token.encode()).hexdigest(),
                    user["id"],
                    time.time() + 43200,
                ),
            )
        return public_user(user), token

    def user_for_token(self, token):
        if not token:
            return None
        with self.connect() as con:
            row = con.execute(
                "SELECT u.* FROM users u JOIN auth_sessions s ON s.user_id=u.id WHERE s.digest=? AND s.expires>?",
                (hashlib.sha256(token.encode()).hexdigest(), time.time()),
            ).fetchone()
        return public_user(row) if row else None

    def logout(self, token):
        with self.connect() as con:
            con.execute(
                "DELETE FROM auth_sessions WHERE digest=?",
                (hashlib.sha256((token or "").encode()).hexdigest(),),
            )

    def create_exam(self, user, title, seconds, mode):
        if user["role"] != "supervisor":
            raise StoreError(403, "감독관 계정만 시험을 만들 수 있습니다.")
        exam = dict(
            id=uuid.uuid4().hex,
            owner_id=user["id"],
            title=title.strip(),
            seconds=seconds,
            mode=mode,
            code=secrets.token_hex(4).upper(),
            accepting=1,
            created=time.time(),
        )
        with self.connect() as con:
            con.execute(
                "INSERT INTO exams VALUES (?,?,?,?,?,?,?,?)", tuple(exam.values())
            )
        return exam

    def list_exams(self, user):
        if user["role"] != "supervisor":
            return []
        with self.connect() as con:
            return [
                dict(row)
                for row in con.execute(
                    "SELECT * FROM exams WHERE owner_id=? ORDER BY created DESC",
                    (user["id"],),
                )
            ]

    def close_exam(self, user, exam_id):
        with self.connect() as con:
            row = con.execute("SELECT * FROM exams WHERE id=?", (exam_id,)).fetchone()
            if not row or row["owner_id"] != user["id"]:
                raise StoreError(404, "시험을 찾을 수 없습니다.")
            con.execute("UPDATE exams SET accepting=0 WHERE id=?", (exam_id,))

    def _session_key(self, attempt_id):
        return hmac.new(
            self._secret, b"perfume-web-session:" + attempt_id.encode(), hashlib.sha256
        ).digest()

    def create_attempt(self, user, code=None, seconds=300):
        if user["role"] != "candidate":
            raise StoreError(403, "응시자 계정으로 참여하세요.")
        with self.connect() as con:
            exam = None
            if code:
                exam = con.execute(
                    "SELECT * FROM exams WHERE code=? AND accepting=1",
                    (code.strip().upper(),),
                ).fetchone()
                if not exam:
                    raise StoreError(
                        404, "참여 코드가 없거나 시험 접수가 종료되었습니다."
                    )
            attempt_id = uuid.uuid4().hex
            header = dict(
                format="perfume-web-v1",
                attempt_id=attempt_id,
                candidate_id=user["id"],
                candidate_name=user["name"],
                exam_id=exam["id"] if exam else None,
                title=exam["title"] if exam else "혼자 연습",
                mode=exam["mode"] if exam else "practice",
                seconds=exam["seconds"] if exam else seconds,
                created=time.time(),
                criteria=DetectionCriteria().as_dict(),
                risk_policy=dict(version=1, review_ratio=1, high_ratio=2),
            )
            first = chain_link(self._session_key(attempt_id), GENESIS, header)
            con.execute(
                "INSERT INTO attempts (id,candidate_id,exam_id,title,mode,seconds,status,created,header,header_chain,head) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    attempt_id,
                    user["id"],
                    header["exam_id"],
                    header["title"],
                    header["mode"],
                    header["seconds"],
                    "preparing",
                    header["created"],
                    canonical(header),
                    first,
                    first,
                ),
            )
        return self.attempt(user, attempt_id)

    def _authorized(self, con, user, attempt_id):
        row = con.execute(
            "SELECT a.*,u.name AS candidate_name,e.owner_id FROM attempts a JOIN users u ON u.id=a.candidate_id LEFT JOIN exams e ON e.id=a.exam_id WHERE a.id=?",
            (attempt_id,),
        ).fetchone()
        if not row or user["id"] not in (row["candidate_id"], row["owner_id"]):
            raise StoreError(404, "응시 기록을 찾을 수 없습니다.")
        return row

    @staticmethod
    def _brief(row):
        result = {
            key: row[key]
            for key in (
                "id",
                "candidate_id",
                "candidate_name",
                "title",
                "mode",
                "seconds",
                "status",
                "created",
                "exam_id",
            )
        }
        result["live"] = json.loads(row["live"])
        return result

    def attempt(self, user, attempt_id):
        with self.connect() as con:
            return self._brief(self._authorized(con, user, attempt_id))

    def list_attempts(self, user):
        with self.connect() as con:
            rows = con.execute(
                "SELECT a.*,u.name AS candidate_name FROM attempts a JOIN users u ON u.id=a.candidate_id LEFT JOIN exams e ON e.id=a.exam_id WHERE a.candidate_id=? OR e.owner_id=? ORDER BY a.created DESC LIMIT 200",
                (user["id"], user["id"]),
            )
            return [self._brief(row) for row in rows]

    def append(self, attempt_id, payload):
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT * FROM attempts WHERE id=?", (attempt_id,)
            ).fetchone()
            if not row or row["footer"]:
                raise StoreError(409, "이미 종료한 기록입니다.")
            seq = con.execute(
                "SELECT COALESCE(MAX(seq),0)+1 FROM audit_events WHERE attempt_id=?",
                (attempt_id,),
            ).fetchone()[0]
            signed = {"seq": seq, **payload}
            link = chain_link(self._session_key(attempt_id), row["head"], signed)
            con.execute(
                "INSERT INTO audit_events VALUES (?,?,?,?)",
                (attempt_id, seq, canonical(signed), link),
            )
            con.execute("UPDATE attempts SET head=? WHERE id=?", (link, attempt_id))
        return link

    def set_live(self, attempt_id, status, live):
        with self.connect() as con:
            con.execute(
                "UPDATE attempts SET status=?,live=? WHERE id=? AND footer IS NULL",
                (status, canonical(live), attempt_id),
            )

    def finalize(self, attempt_id, summary, reason):
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT * FROM attempts WHERE id=?", (attempt_id,)
            ).fetchone()
            if row["footer"]:
                return
            count = con.execute(
                "SELECT COUNT(*) FROM audit_events WHERE attempt_id=?", (attempt_id,)
            ).fetchone()[0]
            status = (
                "finished" if reason in ("submitted", "time_limit") else "interrupted"
            )
            footer = dict(
                ended=time.time(),
                event_count=count,
                summary=summary,
                reason=reason,
                status=status,
            )
            final = chain_link(self._session_key(attempt_id), row["head"], footer)
            con.execute(
                "UPDATE attempts SET status=?,footer=?,final_chain=?,live=? WHERE id=?",
                (status, canonical(footer), final, canonical(summary), attempt_id),
            )

    def detail(self, user, attempt_id):
        with self.connect() as con:
            row = self._authorized(con, user, attempt_id)
            entries = list(
                con.execute(
                    "SELECT * FROM audit_events WHERE attempt_id=? ORDER BY seq",
                    (attempt_id,),
                )
            )
        problems = []
        try:
            header = json.loads(row["header"])
            if not isinstance(header, dict):
                raise ValueError("header must be an object")
        except (ValueError, TypeError):
            header = {}
            problems.append("시험 정보의 JSON 형식이 손상되었습니다.")
        key = self._session_key(attempt_id)
        expected = chain_link(key, GENESIS, header)
        if not hmac.compare_digest(expected, str(row["header_chain"])):
            problems.append("시험 정보의 체인이 일치하지 않습니다.")
        previous = expected
        events = []
        for expected_seq, entry in enumerate(entries, 1):
            try:
                payload = json.loads(entry["payload"])
                if not isinstance(payload, dict):
                    raise ValueError("event must be an object")
            except (ValueError, TypeError):
                payload = {"seq": expected_seq, "kind": "invalid_record"}
                problems.append(f"{expected_seq}번 기록의 JSON 형식이 손상되었습니다.")
            calculated_link = chain_link(key, previous, payload)
            valid = (
                entry["seq"] == expected_seq
                and payload.get("seq") == expected_seq
                and hmac.compare_digest(calculated_link, str(entry["chain"]))
            )
            if not valid:
                problems.append(
                    f"{expected_seq}번 기록의 순서 또는 체인이 일치하지 않습니다."
                )
            events.append({"payload": payload, "chain": entry["chain"], "valid": valid})
            previous = calculated_link
        if not hmac.compare_digest(previous, str(row["head"])):
            problems.append("마지막 이벤트 체인이 일치하지 않습니다.")
        try:
            footer = json.loads(row["footer"]) if row["footer"] else None
            if footer is not None and not isinstance(footer, dict):
                raise ValueError("footer must be an object")
        except (ValueError, TypeError):
            footer = None
            problems.append("종료 기록의 JSON 형식이 손상되었습니다.")
        if row["status"] in ("finished", "interrupted") and footer is None:
            problems.append("종료한 응시에 종료 체인이 없습니다.")
        if footer and (
            footer.get("event_count") != len(events)
            or not hmac.compare_digest(
                chain_link(key, previous, footer), str(row["final_chain"] or "")
            )
        ):
            problems.append("종료 기록 또는 이벤트 수가 일치하지 않습니다.")
        return {
            **self._brief(row),
            "header": header,
            "events": events,
            "footer": footer,
            "final_chain": row["final_chain"],
            "integrity": dict(
                valid=not problems, complete=footer is not None, problems=problems
            ),
        }
