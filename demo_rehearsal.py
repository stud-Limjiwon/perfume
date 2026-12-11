"""합성 랜드마크로 전체 웹 흐름을 리허설한다. 사람 정확도 결과로 사용하지 않는다."""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path

from fastapi.testclient import TestClient

from config.settings import PROJECT_ROOT
from src.web_app import create_app
from src.web_runtime import WebRuntime
from tests.test_neuro_metrics import iris_for
from tests.test_oculomotor import full_face
from tests.test_web import jpeg

SUPERVISOR_PASSWORD = "rehearsal-supervisor"
ORIGIN = {"origin": "http://testserver"}


class RehearsalDetector:
    def __init__(self):
        self.runtime = None

    def detect(self, frame, timestamp_ms):
        value = int(frame[0, 0, 0])
        cal = self.runtime.calibrator
        if self.runtime.phase == "calibrating":
            face = full_face(iris=iris_for(cal.target or (0.5, 0.5)))
        else:
            face = (
                None
                if value == 0
                else full_face(
                    iris=(0.95, 0.5) if value == 200 else (0.5, 0.5),
                    opening=0.02 if value == 50 else 0.3,
                    yaw=40 if value == 150 else 0,
                )
            )
        from types import SimpleNamespace

        return SimpleNamespace(face_landmarks=[face] if face else [])

    def close(self):
        pass


def runtime_factory(store, attempt, factory):
    ticks = [-100_000_000]

    def clock():
        ticks[0] += 100_000_000
        return ticks[0]

    engine = factory()
    runtime = WebRuntime(store, attempt, lambda: engine, clock=clock)
    engine.runtime = runtime
    return runtime


def main():
    folder = (
        PROJECT_ROOT
        / "logs"
        / ("demo-rehearsal-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    )
    app = create_app(
        data_dir=folder,
        detector_factory=RehearsalDetector,
        runtime_factory=runtime_factory,
    )
    records = []
    with TestClient(app) as client:
        response = client.post(
            "/api/exams",
            json={
                "title": "[합성 리허설] 온라인 시험 감독 시스템",
                "seconds": 600,
                "candidate_password": "123456",
                "supervisor_password": SUPERVISOR_PASSWORD,
            },
        )
        response.raise_for_status()
        exam = response.json()
        scenarios = [
            (
                "합성-정상 및 보조지표",
                [(100, 10), (50, 15), (100, 10), (150, 65), (100, 10)],
            ),
            (
                "합성-시선 및 얼굴 미검출",
                [(100, 10), (200, 20), (100, 10), (0, 20), (100, 10)],
            ),
        ]
        for name, script in scenarios:
            response = client.post(
                "/api/candidate/join",
                json={"number": exam["number"], "password": "123456", "name": name},
            )
            response.raise_for_status()
            attempt = response.json()
            with client.websocket_connect(
                f"/ws/attempts/{attempt['id']}", headers=ORIGIN
            ) as ws:
                state = ws.receive_json()
                for _ in range(150):
                    if state["phase"] == "ready":
                        break
                    ws.send_bytes(jpeg())
                    state = ws.receive_json()
                    assert "auxiliary" not in state
                assert state["phase"] == "ready"
                ws.send_json({"type": "start"})
                assert ws.receive_json()["phase"] == "exam"
                for value, count in script:
                    for _ in range(count):
                        ws.send_bytes(jpeg(value))
                        state = ws.receive_json()
                        assert "auxiliary" not in state
                ws.send_json({"type": "finish"})
                assert ws.receive_json()["phase"] == "finished"
            record = client.get(f"/api/supervisor/attempts/{attempt['id']}").json()
            assert record["integrity"]["valid"] and record["integrity"]["complete"]
            records.append(record)
        first = records[0]["footer"]["summary"]
        assert (
            first["level"] == "normal" and first["auxiliary"]["long_eye_closures"] == 1
        )
        assert first["auxiliary"]["head_turn_count"] == 1
        second = records[1]["footer"]["summary"]
        assert second["gaze"]["count"] == second["seat"]["count"] == 1
        text = client.get("/api/supervisor/chains.txt")
        text.raise_for_status()
        (folder / "verification.txt").write_text(text.text, encoding="utf-8")
        evidence = {
            "kind": "synthetic_rehearsal_not_human_accuracy",
            "exam": exam,
            "records": records,
        }
        (folder / "evidence.json").write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rows = "".join(
            f"<tr><td>{r['candidate_name']}</td><td>{r['footer']['summary']['level_label']}</td><td>{r['footer']['summary']['gaze']['count']}</td><td>{r['footer']['summary']['seat']['count']}</td><td>{r['footer']['summary']['auxiliary']['long_eye_closures']}</td><td>{r['footer']['summary']['auxiliary']['head_turn_count']}</td><td>통과</td></tr>"
            for r in records
        )
        (folder / "offline_result.html").write_text(
            "<!doctype html><html lang='ko'><meta charset='utf-8'><title>합성 입력 리허설 결과</title><style>body{font-family:Malgun Gothic,sans-serif;max-width:1050px;margin:40px auto;padding:20px;color:#28343e}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cbd1d6;padding:12px;text-align:left}th{background:#eee}p{line-height:1.7}</style><h1>온라인 시험 감독 시스템</h1><h2>합성 입력 기반 기능 리허설 결과</h2><p>이 자료는 실제 사람의 정확도·성능 측정 결과가 아닙니다. 연결·보정·판정·보조 지표·서명 검증의 동작을 확인한 백업 자료입니다.</p><table><tr><th>합성 시나리오</th><th>정황 단계</th><th>시선 이탈</th><th>얼굴 미검출</th><th>긴 눈 감음</th><th>머리 방향</th><th>체인</th></tr>"
            + rows
            + "</table><p>보조 지표는 의심 단계 계산에 반영하지 않습니다.</p><p><a href='verification.txt'>TXT 기록</a> · <a href='evidence.json'>검증 JSON</a></p></html>",
            encoding="utf-8",
        )
    print("합성 입력 리허설: 통과 (실제 사람 테스트 아님)")
    print(f"결과 폴더: {folder}")
    print(
        f"감독 화면 확인용 시험번호: {exam['number']} / 비밀번호: {SUPERVISOR_PASSWORD}"
    )
    print(
        "기존 시험 DB와 분리된 합성 자료입니다. 실제 사람 측정 결과로 포스터에 사용하지 마세요."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
