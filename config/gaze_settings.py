"""머리 자세 보정 시선 엔진 설정. 근거와 측정 결과는 docs/gaze_engine.md."""

import os

# legacy   : 기존 집중 구역 판정만 사용
# shadow   : 기존 판정을 그대로 쓰고, 새 엔진 결과를 감독관 참고용으로 함께 기록 (기본)
# enhanced : 새 엔진이 시선 이탈·얼굴 미검출을 판정. 기존 결과는 비교용으로 기록
GAZE_ENGINE_MODES = ("legacy", "shadow", "enhanced")
GAZE_ENGINE_ENV = "PERFUME_GAZE_ENGINE"
GAZE_ENGINE_DEFAULT = "shadow"

# 뜬 눈 기준 대비 이 비율보다 좁으면 감은 눈. 화면 아래를 보기만 해도 눈꺼풀이 내려오므로
# 기존 0.75 대신 0.5를 쓴다 (공개 데이터에서 아래를 볼 때 감음으로 보는 비율 7.7% → 0.4%).
CLOSED_OPENING_RATIO = 0.5
MIN_OPENING = 0.08  # 개인 기준이 없을 때의 절대 하한 (눈 너비 대비)

MIN_CALIBRATION_SAMPLES = 3  # 보정점 하나의 최소 유효 프레임
MIN_CALIBRATION_TARGETS = 4  # 5점 중 유효해야 하는 점
MAX_RESIDUAL_RATIO = 0.8  # 보정 잔차가 보정점 퍼짐의 이 비율을 넘으면 점을 따라보지 않은 것
CLEAR_OFF_DISTANCE = 1.0  # 신뢰도가 낮은 프레임은 예상 오차 1표준편차를 더 벗어나야 이탈로 본다
UNCERTAIN_RECORD_MS = 3000  # 이보다 긴 판정 보류 구간을 서명 기록에 남긴다
RECENT_SECONDS = 60  # 감독관 화면의 최근 상태 띠


def gaze_engine_mode(value: str | None = None) -> str:
    """명시한 값 → 환경 변수 → 기본값 순서로 엔진 모드를 정한다."""
    mode = value or os.environ.get(GAZE_ENGINE_ENV) or GAZE_ENGINE_DEFAULT
    if mode not in GAZE_ENGINE_MODES:
        raise ValueError(f"시선 엔진 모드는 {', '.join(GAZE_ENGINE_MODES)} 중 하나입니다.")
    return mode
