"""뇌공학(안구운동·수동형 BCI) 보조 지표 설정.

기존 이탈 판정(config/settings.py)과 분리한다. 이 값들은 판정을 바꾸지 않고
감독자 검토용 보조 지표만 계산한다. 근거 문헌은 docs/neuro_basis.md에 정리했다.
모든 값은 문헌 기반 초기값이며 팀 촬영 데이터로 조정해야 한다.
"""

# 1) 눈 깜빡임: Eye Aspect Ratio (Soukupova & Cech, 2016)
EAR_CLOSED_THRESHOLD = 0.20  # 이보다 작으면 감은 눈. 보정 시 개인 기준으로 바꾼다
EAR_BASELINE_RATIO = 0.75  # 개인 기준 = 뜬 눈 EAR 중앙값 × 이 비율
BLINK_MIN_MS = 50  # 이보다 짧은 감김은 검출 잡음
BLINK_MAX_MS = 500  # 일반 깜빡임 길이 상한. 넘으면 "긴 눈 감음"으로 따로 센다

# 2) 시선 신호 상태공간 필터 (BCI 디코더의 Kalman filter, Wu et al., 2006)
KALMAN_PROCESS_NOISE = 4.0  # 가속도 잡음 (동공 비율/초^2)^2
KALMAN_MEASUREMENT_NOISE = 1e-4  # 랜드마크 측정 잡음 (동공 비율)^2

# 3) 고정(fixation)·도약(saccade) 분리
#    I-DT 고정 검출 (Salvucci & Goldberg, 2000), 적응형 속도 임계값 (Engbert & Kliegl, 2003)
FIXATION_DISPERSION = 0.06  # 동공 비율 단위 분산 한계 (x범위 + y범위)
FIXATION_MIN_MS = 100  # 고정으로 인정하는 최소 시간
SACCADE_LAMBDA = 6.0  # 속도 임계값 = λ × (중앙값 기반 속도 표준편차)
SACCADE_VELOCITY_WINDOW = 300  # 임계값 계산에 쓰는 최근 속도 표본 수
SACCADE_MIN_VELOCITY = 0.5  # 동공 비율/초. 잡음이 매우 작을 때 임계값 하한

# 4) 머리 자세: 큰 시선 이동은 머리 회전을 동반한다 (Freedman, 2008)
HEAD_YAW_LIMIT_DEG = 25.0  # 보정 때 머리 방향 대비 좌우 회전 한계
HEAD_PITCH_LIMIT_DEG = 20.0  # 보정 때 머리 방향 대비 상하 회전 한계
HEAD_TURN_MS = 1000  # 이 시간보다 오래 돌리면 머리 돌림 1회 (기존 이탈 기준과 동일)

# 5) 주의 상태 디코더 (수동형 BCI 방식의 2상태 HMM, Zander & Kothe, 2011)
#    확률값은 사전값이다. 라벨이 있는 촬영 데이터가 생기면 fit_emissions()로 다시 추정한다.
HMM_ON_TO_OFF_PER_S = 0.05  # 과제 집중 → 이탈로 바뀌는 초당 비율
HMM_OFF_TO_ON_PER_S = 0.5  # 이탈 → 집중으로 돌아오는 초당 비율
HMM_EMISSIONS = {
    # 관측: (P(관측=1 | 집중), P(관측=1 | 이탈))
    "gaze_out": (0.10, 0.80),
    "head_turned": (0.05, 0.60),
    "face_missing": (0.02, 0.50),
    "eyes_closed": (0.05, 0.20),
}

# 6) 이탈 방향 분석: 생각할 때의 시선 회피(Glenberg et al., 1998) vs 같은 곳 반복 응시
DIRECTION_SECTORS = 8
REPEATED_DIRECTION_MIN_EVENTS = 3
REPEATED_DIRECTION_SHARE = 0.6

# ---------------------------------------------------------------------------
# 확장 지표 (src/neuro_metrics.py)
# ---------------------------------------------------------------------------

# 7) 시선 → 화면 좌표 디코더: ridge 회귀 (WebGazer의 회귀 방식, BCI 선형 디코더와 같은 구조)
GAZE_MAP_ORDER = 1  # 1: 선형. 보정 점이 9개 이상이면 2 가능
# 머리 yaw·pitch도 입력으로 쓸지. 5점 보정에서는 머리가 거의 고정이라 각도가 잡음뿐이고,
# 표준화하면 그 잡음이 커져 과적합된다(실측 교차검증 오차 0.69). 보정 점·머리 움직임이 많을 때만 켠다.
GAZE_MAP_USE_HEAD = False
# 디코더 품질 관문: 교차검증 오차(화면 0~1 좌표)가 이보다 크면 시선 좌표를 "신뢰 불가"로 보고 쓰지 않는다.
# 실측(640×480 웹캠, 5점): 교차검증 0.58~0.69, 학습 오차 0.41 → 화면 좌표 해독에는 신호가 부족함
GAZE_MAP_MAX_ERROR = 0.25
GAZE_MAP_RIDGE = 1e-2  # 과적합 방지 정규화 강도

# 8) 주의 모드 계수 K (Krejtz et al., 2017): K>0 집중(focal), K<0 탐색(ambient)
K_MIN_FIXATIONS = 5  # K를 계산하는 최소 고정 수
K_WINDOW_MS = 10_000  # 시험 전체 기준으로 z점수를 낸 뒤 이 구간마다 평균 K를 낸다
# (전체 평균 K는 정의상 0이므로 구간별 변화로 탐색→집중 흐름을 본다)

# 9) 시선 엔트로피 (Shiferaw et al., 2019): 집중 구역 3×3 칸 + 구역 밖 1칸
ENTROPY_GRID = 3

# 10) PERCLOS (Dinges et al., 1998): 눈꺼풀이 80% 이상 감긴 시간 비율
PERCLOS_WINDOW_MS = 60_000
PERCLOS_CLOSURE = 0.8  # 감김 정도 = 1 - EAR / 뜬 눈 EAR
PERCLOS_ALERT = 0.15  # 참고 표시 기준(초기값). 연구마다 다르므로 데이터로 조정

# 11) 비정상성(드리프트) 감시 (Shenoy et al., 2006): 보정 때와 자세가 달라지면 재보정 권고
DRIFT_YAW_DEG = 10.0
DRIFT_PITCH_DEG = 10.0
DRIFT_SCALE = 0.15  # 두 눈꼬리 거리(화면 대비) 변화율: 카메라와의 거리 변화
DRIFT_HOLD_MS = 5000  # 이 시간보다 오래 벗어나 있으면 재보정 권고
