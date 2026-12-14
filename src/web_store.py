"""계정 없는 1회성 시험, 접속 세션, 서버 보관 기록. 브라우저에는 서명 키를 전달하지 않는다."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import time
import uuid
import unicodedata

from src.attention_detection import DetectionCriteria
from src.session_log import GENESIS, chain_link

SESSION_SECONDS = 43200
RISK_ORDER = {"high": 0, "review": 1, "notice": 2, "normal": 3}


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


def password_matches(password, stored):
    return hmac.compare_digest(password_digest(password, stored.split("$")[1]), stored)


def token_digest(token):
    return hashlib.sha256((token or "").encode()).hexdigest()


def public_exam(row):
    return {
        key: row[key]
        for key in ("id", "number", "title", "seconds", "accepting", "created", "ended")
    }


def report_text(value):
    """기존 기록도 TXT 한 줄 안에 표시한다. 저장 값과 서명은 변경하지 않는다."""
    escapes = {"\n": r"\n", "\r": r"\r", "\t": r"\t"}
    return "".join(
        escapes.get(c, f"\\u{ord(c):04x}")
        if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")
        else c
        for c in str(value)
    )


def report_number(value, divisor=1, decimals=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        return "[손상된 값]"
    try:
        number = value / divisor
    except OverflowError:
        return "[손상된 값]"
    return f"{number:.{decimals}f}" if decimals is not None else str(value)


def gaze_engine_lines(engine):
    """두 판정 방식의 결과를 나란히 적는다. 손상된 값은 report_number가 표시한다."""
    if not isinstance(engine, dict) or not engine.get("available"):
        return []
    judge = "새 엔진" if engine.get("mode") == "enhanced" else "기존 방식"
    lines = [f"  시선 엔진 비교 (판정: {judge})"]
    for key, label in (("enhanced", "새 엔진"), ("legacy", "기존")):
        result = engine.get(key)
        gaze = result.get("gaze") if isinstance(result, dict) else None
        if isinstance(gaze, dict):
            lines.append(
                f"    시선 이탈 {label}: {report_number(gaze.get('count', 0))}회 / "
                f"{report_number(gaze.get('total_ms', 0), 1000, 1)}초"
            )
    coverage = engine.get("coverage")
    if isinstance(coverage, (int, float)) and 0 <= coverage <= 1:
        lines.append(f"    시선을 판정한 시간 비율: {coverage * 100:.1f}%")
    return lines


class WebStore:
    """서버 SQLite 저장소. 한 이벤트의 순번/체인 갱신을 같은 트랜잭션으로 처리한다."""

    def __init__(self, directory: Path, secret: bytes | None = None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # 계정 기반 v1 DB(perfume.sqlite3)와 스키마가 달라 파일을 분리한다.
        self.path = self.directory / "exams.sqlite3"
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
                CREATE TABLE IF NOT EXISTS exams (
                    id TEXT PRIMARY KEY, number TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL, seconds INTEGER NOT NULL,
                    candidate_password TEXT NOT NULL, supervisor_password TEXT NOT NULL,
                    accepting INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL, ended REAL
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    id TEXT PRIMARY KEY, exam_id TEXT NOT NULL REFERENCES exams(id),
                    candidate_name TEXT NOT NULL, title TEXT NOT NULL,
                    seconds INTEGER NOT NULL, status TEXT NOT NULL, created REAL NOT NULL,
                    header TEXT NOT NULL, header_chain TEXT NOT NULL, head TEXT NOT NULL,
                    live TEXT NOT NULL DEFAULT '{}', footer TEXT, final_chain TEXT
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    attempt_id TEXT NOT NULL REFERENCES attempts(id), seq INTEGER NOT NULL,
                    payload TEXT NOT NULL, chain TEXT NOT NULL,
                    PRIMARY KEY(attempt_id, seq)
                );
                CREATE TABLE IF NOT EXISTS access_sessions (
                    digest TEXT PRIMARY KEY,
                    role TEXT NOT NULL CHECK(role IN ('candidate','supervisor')),
                    exam_id TEXT NOT NULL REFERENCES exams(id),
                    attempt_id TEXT REFERENCES attempts(id),
                    expires REAL NOT NULL
                );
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

    # ── 접속 세션 ───────────────────────────────────────────────
    def _issue(self, con, role, exam_id, attempt_id=None):
        token = secrets.token_urlsafe(32)
        con.execute("DELETE FROM access_sessions WHERE expires<?", (time.time(),))
        con.execute(
            "INSERT INTO access_sessions VALUES (?,?,?,?,?)",
            (
                token_digest(token),
                role,
                exam_id,
                attempt_id,
                time.time() + SESSION_SECONDS,
            ),
        )
        return token

    def session(self, token, role):
        if not token:
            return None
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM access_sessions WHERE digest=? AND role=? AND expires>?",
                (token_digest(token), role, time.time()),
            ).fetchone()
        return dict(row) if row else None

    def end_session(self, token):
        with self.connect() as con:
            con.execute(
                "DELETE FROM access_sessions WHERE digest=?", (token_digest(token),)
            )

    # ── 감독관 ─────────────────────────────────────────────────
    def create_exam(self, title, seconds, candidate_password, supervisor_password):
        if candidate_password == supervisor_password:
            raise StoreError(
                422, "감독관 비밀번호는 응시 비밀번호와 다르게 설정하세요."
            )
        with self.connect() as con:
            for _ in range(20):
                number = f"{secrets.randbelow(90_000_000) + 10_000_000}"
                if not con.execute(
                    "SELECT 1 FROM exams WHERE number=?", (number,)
                ).fetchone():
                    break
            else:
                raise StoreError(503, "시험번호를 만들지 못했습니다. 다시 시도하세요.")
            exam = dict(
                id=uuid.uuid4().hex,
                number=number,
                title=title.strip(),
                seconds=seconds,
                candidate_password=password_digest(candidate_password),
                supervisor_password=password_digest(supervisor_password),
                accepting=1,
                created=time.time(),
                ended=None,
            )
            con.execute(
                "INSERT INTO exams VALUES (?,?,?,?,?,?,?,?,?)", tuple(exam.values())
            )
            token = self._issue(con, "supervisor", exam["id"])
        return public_exam(exam), token

    def _exam_by_number(self, con, number, field, password):
        row = con.execute(
            "SELECT * FROM exams WHERE number=?", (number.strip(),)
        ).fetchone()
        # 존재하지 않는 시험번호도 같은 비용으로 계산해 시험번호 존재 여부를 숨긴다.
        stored = row[field] if row else password_digest("invalid-exam", "0" * 32)
        if not password_matches(password, stored) or not row:
            raise StoreError(401, "시험번호 또는 비밀번호가 맞지 않습니다.")
        return row

    def supervisor_login(self, number, password):
        with self.connect() as con:
            exam = self._exam_by_number(con, number, "supervisor_password", password)
            token = self._issue(con, "supervisor", exam["id"])
        return public_exam(exam), token

    def exam(self, exam_id):
        with self.connect() as con:
            row = con.execute("SELECT * FROM exams WHERE id=?", (exam_id,)).fetchone()
        if not row:
            raise StoreError(404, "시험을 찾을 수 없습니다.")
        return public_exam(row)

    def end_exam(self, exam_id):
        with self.connect() as con:
            con.execute(
                "UPDATE exams SET accepting=0, ended=COALESCE(ended, ?) WHERE id=?",
                (time.time(), exam_id),
            )
        return self.exam(exam_id)

    def list_attempts(self, exam_id):
        with self.connect() as con:
            rows = con.execute(
                "SELECT * FROM attempts WHERE exam_id=? ORDER BY created", (exam_id,)
            )
            attempts = [self._brief(row) for row in rows]
        attempts.sort(
            key=lambda a: (RISK_ORDER.get(str(a["live"].get("level")), 3), a["created"])
        )
        return attempts

    # ── 응시자 ─────────────────────────────────────────────────
    def _session_key(self, attempt_id):
        return hmac.new(
            self._secret, b"perfume-web-session:" + attempt_id.encode(), hashlib.sha256
        ).digest()

    def join(self, number, password, name):
        name = name.strip()
        if not name:
            raise StoreError(422, "이름을 입력하세요.")
        if any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for c in name):
            raise StoreError(422, "이름에는 줄바꿈이나 제어 문자를 사용할 수 없습니다.")
        with self.connect() as con:
            exam = self._exam_by_number(con, number, "candidate_password", password)
            if not exam["accepting"]:
                raise StoreError(403, "이미 종료된 시험입니다.")
            attempt_id = uuid.uuid4().hex
            header = dict(
                format="perfume-web-v2",
                attempt_id=attempt_id,
                exam_id=exam["id"],
                exam_number=exam["number"],
                candidate_name=name,
                title=exam["title"],
                seconds=exam["seconds"],
                created=time.time(),
                criteria=DetectionCriteria().as_dict(),
                risk_policy=dict(version=1, review_ratio=1, high_ratio=2),
            )
            first = chain_link(self._session_key(attempt_id), GENESIS, header)
            con.execute(
                "INSERT INTO attempts (id,exam_id,candidate_name,title,seconds,status,created,header,header_chain,head) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    attempt_id,
                    exam["id"],
                    name,
                    header["title"],
                    header["seconds"],
                    "preparing",
                    header["created"],
                    canonical(header),
                    first,
                    first,
                ),
            )
            token = self._issue(con, "candidate", exam["id"], attempt_id)
        return self.attempt(attempt_id), token

    @staticmethod
    def _brief(row):
        result = {
            key: row[key]
            for key in (
                "id",
                "exam_id",
                "candidate_name",
                "title",
                "seconds",
                "status",
                "created",
            )
        }
        try:
            live = json.loads(row["live"])
            if not isinstance(live, dict):
                raise ValueError("live summary must be an object")
        except (ValueError, TypeError):
            live = dict(
                level="review", level_label="검토 필요", note="실시간 요약 형식 손상"
            )
        result["live"] = live
        return result

    def _row(self, con, attempt_id, exam_id=None):
        row = con.execute("SELECT * FROM attempts WHERE id=?", (attempt_id,)).fetchone()
        if not row or (exam_id is not None and row["exam_id"] != exam_id):
            raise StoreError(404, "응시 기록을 찾을 수 없습니다.")
        return row

    def attempt(self, attempt_id, exam_id=None):
        with self.connect() as con:
            return self._brief(self._row(con, attempt_id, exam_id))

    # ── 기록·체인 ───────────────────────────────────────────────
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

    def detail(self, attempt_id, exam_id=None):
        with self.connect() as con:
            row = self._row(con, attempt_id, exam_id)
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
        if footer is not None and not isinstance(footer.get("summary"), dict):
            problems.append("종료 요약이 없거나 형식이 손상되었습니다.")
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
            "header_chain": row["header_chain"],
            "events": events,
            "footer": footer,
            "final_chain": row["final_chain"],
            "integrity": dict(
                valid=not problems, complete=footer is not None, problems=problems
            ),
        }

    def chain_report(self, exam_id):
        """손상된 기록도 검증 결과를 포함해 내보낸다. 키와 비밀번호는 제외한다."""
        exam = self.exam(exam_id)

        def stamp(value):
            try:
                return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(value))
            except (TypeError, ValueError, OverflowError, OSError):
                return "[손상된 시각]"

        lines = [
            "온라인 시험 감독 시스템 - 시험 체인 기록",
            "=" * 60,
            f"시험번호: {report_text(exam['number'])}",
            f"시험명: {report_text(exam['title'])}",
            f"시험 시간: {report_number(exam['seconds'], 60, 0)}분",
            f"개설: {stamp(exam['created'])}",
            f"종료: {stamp(exam['ended']) if exam['ended'] else '진행 중'}",
            f"내려받은 시각: {stamp(time.time())}",
            "체인 방식: HMAC-SHA256 (응시별 서명 키는 서버에만 보관)",
            "",
        ]
        attempts = self.list_attempts(exam_id)
        if not attempts:
            lines.append("응시 기록이 없습니다.")
        for index, brief in enumerate(attempts, 1):
            record = self.detail(brief["id"], exam_id)
            footer = record["footer"]
            raw_summary = (
                footer.get("summary") if footer is not None else record["live"]
            )
            summary = raw_summary if isinstance(raw_summary, dict) else {}
            integrity = record["integrity"]
            lines += [
                "-" * 60,
                f"[{index}] {report_text(record['candidate_name'])}",
                f"  응시 ID: {report_text(record['id'])}",
                f"  상태: {report_text(record['status'])}",
                f"  정황 단계: {report_text(summary.get('level_label') or summary.get('level') or '요약 없음')}",
            ]
            for kind, label in (("gaze", "시선 이탈"), ("seat", "얼굴 미검출")):
                metric = summary.get(kind, {})
                if not isinstance(raw_summary, dict) or not isinstance(metric, dict):
                    lines.append(f"  {label}: [손상된 요약]")
                else:
                    count = report_number(metric.get("count", 0))
                    seconds = report_number(metric.get("total_ms", 0), 1000, 1)
                    lines.append(f"  {label}: {count}회 / {seconds}초")
            auxiliary = summary.get("auxiliary")
            if isinstance(auxiliary, dict):
                lines.append("  보조 측정: 감독관 참고용 (의심 단계 미반영)")
                for key, label in (
                    ("blink_count", "관측 깜빡임"),
                    ("long_eye_closures", "긴 눈 감음"),
                    ("head_turn_count", "머리 방향 변화"),
                    ("recalibration_recommended", "자세 확인 안내"),
                ):
                    lines.append(
                        f"    {label}: {report_number(auxiliary.get(key, 0))}회"
                    )
                lines.append(
                    f"    유효 눈 관측 시간: {report_number(auxiliary.get('perclos_observed_ms', 0), 1000, 1)}초"
                )
                ratio = auxiliary.get("perclos_last")
                if (
                    isinstance(ratio, (int, float))
                    and not isinstance(ratio, bool)
                    and 0 <= ratio <= 1
                ):
                    lines.append(f"    눈 감음 시간 비율(참고): {ratio * 100:.1f}%")
                else:
                    lines.append("    눈 감음 시간 비율(참고): 유효 관측 부족")
                lines.append(
                    f"    저속/표본 부족: {bool(auxiliary.get('low_sample_rate', True))}"
                )
                lines += gaze_engine_lines(auxiliary.get("gaze_engine"))
            verification = (
                "통과"
                if integrity["valid"]
                else "불일치 - "
                + " ".join(report_text(p) for p in integrity["problems"])
            )
            lines.append(
                f"  서버 검증: {verification}"
                + ("" if integrity["complete"] else " (종료 기록 없음)")
            )
            lines.append(f"  header_chain: {report_text(record['header_chain'])}")
            for entry in record["events"]:
                payload = entry["payload"]
                duration = payload.get("duration_ms")
                extra = (
                    " " + report_number(duration, 1000, 1) + "s"
                    if duration is not None
                    else ""
                )
                offset = report_number(payload.get("start_ms", 0), 1000, 1)
                lines.append(
                    f"  #{report_text(payload.get('seq'))} {report_text(payload.get('kind'))}{extra} @{offset}s: {report_text(entry['chain'])}"
                )
            lines.append(f"  final_chain: {report_text(record['final_chain'] or '-')}")
        return "\n".join(lines) + "\n"
