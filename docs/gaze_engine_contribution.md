# 시선 엔진 브랜치의 변경 내역

기준: `main`의 `cd26a24`. 브랜치: `feature/neuro-gaze-enhancement`. 작업자 GitHub 계정: `serinacode` (구현에 Claude Code를 사용함).

Git 기록으로 알 수 있는 것은 누가 커밋했는지뿐이다. 아이디어를 누가 먼저 냈는지는 여기서 판단하지 않는다.

## 이미 있던 것 (이 브랜치의 기여가 아님)

- 얼굴·홍채 랜드마크, 5점 보정, 집중 구역 판정, 자리 이탈 판정
- 웹 시험 서비스(개설·입장·감독·제출), 서버 저장, HMAC 체인
- 눈 감음·머리 방향·자세 보조 지표
- MPIIFaceGaze 1,500장 랜드마크 평가(`docs/evaluation/mpiifacegaze-seed42`)

## 새로 만든 것

| 내용 | 파일 |
| --- | --- |
| 눈꼬리 기준 특징, 머리 자세, 품질 | `src/gaze_geometry.py` |
| 시선 회귀, 양안 평균, 개인 보정 | `src/gaze_model.py`, `config/gaze_model_v1.npz` |
| 시간 필터와 이벤트 재구성 | `src/gaze_state.py` |
| 실시간 엔진과 모드 설정 | `src/gaze_engine.py`, `config/gaze_settings.py` |
| 학습·평가·재생·속도·그래프 | `training/gaze_dataset.py`, `evaluate_gaze.py`, `evaluate_temporal.py`, `replay_exam.py`, `benchmark_gaze.py`, `report_gaze.py` |
| 사람 대상 실험 도구 (실험은 미실시) | `training/webcam_experiment.py` |
| 테스트 63개 | `tests/test_gaze_*.py`, `tests/test_webcam_experiment.py` |
| 문서와 결과 | `docs/gaze_engine.md`, `docs/evaluation/gaze-engine-v1/` |

## 기존 파일에서 고친 것

| 파일 | 변경 |
| --- | --- |
| `src/web_runtime.py` | 깜빡임 중복 기록 수정, 새 엔진 연결 |
| `src/landmarks.py` | 머리 자세 행렬 출력 켜기 |
| `src/web_store.py` | TXT 기록에 엔진 요약 추가 |
| `exam.py` | `--gaze-engine` 옵션 |
| `web/app.js`, `index.html`, `styles.css` | 감독관 화면의 엔진 결과 |
| `README.md`, `docs/detection_rules.md` | 설명 갱신 |

기존 테스트 231개는 지우거나 고치지 않았다.
