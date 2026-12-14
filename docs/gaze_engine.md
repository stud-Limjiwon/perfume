# 머리 자세 보정 시선 엔진

한 줄 요약: **눈동자만 보던 판정을 "머리 방향 + 두 눈 + 눈 영상"으로 실제 시선을 계산하는 판정으로 바꾸고, 끊긴 순간을 이어 이탈 한 번을 한 번으로 기록한다.**

측정 결과는 [평가 보고서](evaluation/gaze-engine-v1/README.md)에 있다.

## 1. 왜 바꿨나

| 사람의 눈에서 일어나는 일 | 기존 방식의 문제 | 새 엔진 |
| --- | --- | --- |
| 시선 = 머리 방향 + 눈 방향. 고개를 돌려도 눈이 반대로 돌아 화면을 볼 수 있다 (Freedman, 2008) | 눈 안의 홍채 위치만 본다 | 머리 자세를 함께 넣어 시선 방향을 계산 |
| 아래를 보면 윗눈꺼풀이 같이 내려온다 (Becker & Fuchs, 1988) | 눈꺼풀을 세로 기준으로 써서 아래 시선이 작게 보인다 | 눈꺼풀이 아니라 눈꼬리를 기준으로 잰다 |
| 1분에 평균 17번쯤 깜빡인다 (Bentivoglio 외, 1997) | 웹 판정은 깜빡일 때마다 이탈을 끝내 한 번을 여러 번으로 셌다 | 깜빡임은 이탈의 일부로 잇는다 |

사람의 눈 움직임에서 **착안한 영상처리 알고리즘**이다. 뇌 활동, 전정안반사, 미세도약, 주의력·긴장 같은 인지 상태는 측정하지 않는다. 시선 이탈은 부정행위나 낮은 주의력을 뜻하지 않는다.

## 2. 처리 순서

```text
웹캠 JPEG → MediaPipe(얼굴 점 478개 + 머리 자세)
  → 눈 특징·품질 (src/gaze_geometry.py)
  → 시선 방향·불확실성 (src/gaze_model.py)
  → 개인 보정으로 화면 좌표 (src/gaze_model.py)
  → 화면 안 / 밖 / 눈 감음 / 판정 보류 / 얼굴 없음 (src/gaze_engine.py)
  → 이벤트 재구성 (src/gaze_state.py)
  → 감독관 화면 + HMAC 기록 (src/web_runtime.py, web/app.js)
```

## 3. 수식

**좌표계.** 카메라 좌표: x 오른쪽, y 아래, z 카메라에서 멀어지는 쪽(영상은 좌우 반전하지 않음). 시선 벡터 g의 각도는 `yaw = atan2(−gx, −gz)`, `pitch = asin(−gy)`이고 `g_카메라 = R·g_머리`이다.

**눈 특징.** 눈꼬리 두 점의 벡터를 a, a를 90° 돌린 벡터를 n, 눈꼬리 중점을 m, 홍채 중심을 I라고 하면

```text
u = (I − m)·a / |a|²      v = (I − m)·n / |a|²      벌어짐 = 눈꺼풀 간격 / |a|
```

위치·크기·고개 기울임이 바뀌어도 값이 같다(`tests/test_gaze_geometry.py`).

**정규화.** 카메라를 얼굴 쪽으로 돌리고 고개 기울임을 없앤 가상 카메라에서 계산한다. 얼굴이 영상의 어디에 있는지는 모델에 주지 않는다. 학습 사진은 모두 화면을 본 사진이라 얼굴 위치를 주면 "얼굴이 왼쪽에 있으면 오른쪽을 본다"는 지름길을 배우기 때문이다. 실제로 그 정보를 주면 공개 데이터 점수는 조금 올라가지만 쓰지 않았다.

**시선 회귀.** 눈마다 `[u, v, 벌어짐, 머리 yaw, 머리 pitch]`의 1·2차항 20개와 30×18 눈 영상 540화소로 ridge 회귀한다.

```text
W* = argmin Σ_참가자 (1/n) Σ |y − Wx|² + λ|W|²
```

왼쪽 눈을 거울에 비추면 오른쪽 눈이므로 좌우를 뒤집은 표본도 학습에 쓴다. 최종 각도는 **쓸 수 있는 눈의 평균**이다. 한쪽 눈이 가려지면 다른 눈만 쓴다.

**불확실성.** 눈 벌어짐·크기·대비·선명도·반사·머리 각도로 예상 오차 크기를 예측한다(가중치는 0 이상으로 제한). 판정 보류에만 쓰며 "맞을 확률"이 아니다.

**개인 보정.** 얼굴 위치 t와 시선 g로 카메라가 있는 평면과의 교점 `p = t − (t_z / g_z)·g` (cm)를 구한다. 머리를 옮겨도 같은 곳을 보면 p가 같다. p를 화면 좌표로 바꾸는 아핀 변환 C는 기존 5점 보정의 같은 프레임으로 MAP 추정한다.

```text
t = [p,1]·C + ε,   C ~ N(C₀(k), Σ₀(k)),   ε ~ N(0, σ²/k²)
```

C₀, Σ₀, σ는 학습 참가자에게서 얻고, 화면 크기 배율 k는 보정점의 주변가능도로 고른다. 보정은 시험 시작 전에 고정하며 시험 중 시선으로 갱신하지 않는다.

**화면 안/밖.** 화면 좌표 (u, v)가 사각형 밖으로 나간 정도를 예상 오차의 표준편차로 나눈 값 − 허용 오차가 0보다 크면 밖이다.

**눈 감음.** 벌어짐이 개인 기준의 50% 아래면 감은 눈이다. 기존 75% 기준은 아래를 보기만 해도 감은 눈으로 보는 일이 있었다.

**판정 보류.** 흐리거나 고개를 크게 돌려 믿기 어려운 프레임은 보류한다. 단, 분명히 벗어난 경우(예상 오차 1표준편차 이상)는 보류하지 않고 이탈로 본다. 보류로 오탐을 숨기지 않도록 보류 시간과 판정한 시간 비율을 항상 함께 표시한다.

## 4. 이벤트 재구성 규칙

모두 프레임 수가 아니라 **시각(ms)** 기준이라 FPS가 달라도 같은 규칙이다.

| 상황 | 처리 |
| --- | --- |
| 한두 프레임만 튄 값 | 최근 0.9초의 중앙값으로 판정해 무시. 그만큼 시작이 늦게 잡힐 수 있다 |
| 0.5초 이하 눈 감음 | 이탈을 끊지 않고 시간에 포함 |
| 3초 이하 측정 공백(보류·긴 눈 감음·연결 지연) 앞뒤가 모두 이탈 | 한 이벤트로 잇되, **못 본 시간은 지속 시간에서 뺀다** |
| 0.25초보다 짧은 복귀 | 이탈 계속 |
| 1초 이하 이탈 | 기록하지 않음 (기존 기준 유지) |
| 얼굴이 1초 넘게 사라짐 | 시선 이탈을 닫고 얼굴 미검출로 기록 (이중 집계 없음) |

## 5. 켜는 방법

```powershell
.\.venv\Scripts\python.exe exam.py                          # shadow (기본)
.\.venv\Scripts\python.exe exam.py --gaze-engine enhanced   # 새 엔진이 판정
.\.venv\Scripts\python.exe exam.py --gaze-engine legacy     # 기존만
```

| 모드 | 판정 | 감독관 화면 |
| --- | --- | --- |
| `legacy` | 기존 | 기존과 같음 |
| `shadow` (기본) | 기존 | 새 엔진 결과를 비교용으로 함께 표시 |
| `enhanced` | **새 엔진** | 기존 결과를 비교용으로 함께 표시 |

환경 변수 `PERFUME_GAZE_ENGINE`으로도 정할 수 있다. 응시자에게는 어느 모드에서도 엔진 결과를 보내지 않는다. 기본이 `shadow`인 이유는 사람이 연속으로 움직이는 실험이 아직 없기 때문이다.

## 6. 기록

- 시작 이벤트에 엔진 모드, 가중치 파일 SHA-256, 시간 설정, 개인 보정 계수를 남긴다.
- 판정한 쪽의 이벤트는 `gaze`/`seat`, 비교용은 `compare_gaze`/`compare_seat`, 3초 넘는 보류는 `gaze_uncertain`으로 남긴다. 비교용은 의심 단계에 반영하지 않는다.
- 새 항목은 기존 HMAC 체인 안의 JSON에 들어가므로 DB 구조는 그대로이고 예전 기록도 그대로 검증된다.
- **HMAC 체인은 기록이 바뀌지 않았음을 보일 뿐, 시선 추정이 맞다는 증거가 아니다.**

## 7. 다시 만들기

```powershell
# 공식 Data.zip(957MB, DaRUS doi:10.18419/DARUS-3240)을 data/raw/MPIIFaceGaze/에 둔 뒤
.\.venv\Scripts\python.exe -m training.gaze_dataset --workers 7
.\.venv\Scripts\python.exe -m training.evaluate_gaze      # 학습·평가·가중치 저장
.\.venv\Scripts\python.exe -m training.evaluate_temporal  # 합성 시계열
.\.venv\Scripts\python.exe -m training.replay_exam        # 실제 서비스 경로 재생
.\.venv\Scripts\python.exe -m training.benchmark_gaze     # 처리 시간
.\.venv\Scripts\python.exe -m training.report_gaze        # 그래프·표
```

`config/gaze_model_v1.npz`는 MPIIFaceGaze로 학습한 파생물이라 **CC BY-NC-SA 4.0(비상업, 출처 표시, 동일 조건)**을 따른다. 원본 사진과 특징 파일은 Git에 올리지 않는다.

## 8. 사람 대상 실험

`training/webcam_experiment.py`가 지시 화면, 독립 정답 표시, 분석을 맡는다. 지시한 시각은 정답으로 쓰지 않는다. **아직 실행하지 않았으므로 사람 대상 결과는 미측정이다.**

```powershell
.\.venv\Scripts\python.exe -m training.webcam_experiment run --participant A01 --condition normal --consent
.\.venv\Scripts\python.exe -m training.webcam_experiment annotate logs/experiment/<세션> --annotator kim
.\.venv\Scripts\python.exe -m training.webcam_experiment analyze logs/experiment/<세션>
```

## 9. 한계

- 평가는 노트북으로 찍은 15명의 정지 사진이다. 연속 동작, 실제 시험, 조명·안경 조건별 성능은 미측정이다.
- 사진은 모두 화면을 본 것이라 화면 밖 시선은 "화면 가운데 절반만 시험 화면으로 본다"는 설정으로 만들었다. 실제로 책상이나 옆자리를 보는 큰 각도는 평가 범위 밖이다.
- 고개를 15° 넘게 돌린 사진은 적어(5명) 그 구간의 값은 불확실하다.
- 웹캠 화각을 모르므로 얼굴 거리는 근삿값이다. 개인 보정이 일부를 흡수한다.
- 데이터셋이 주는 머리 각도 라벨은 일부 참가자(p11 등)에서 얼굴 점으로 잰 각도와 거의 상관이 없었다. 각도별 표는 MediaPipe로 잰 각도로 나눴으므로 기존 `mpiifacegaze-seed42` 표와 구간이 다르다.

## 10. 참고문헌

초록과 서지 정보를 확인한 문헌만 적었다.

- Becker & Fuchs (1988), J. Neurophysiol. doi:10.1152/jn.1988.60.4.1227
- Stahl (1999), Exp. Brain Res. doi:10.1007/s002210050715
- Bentivoglio et al. (1997), Mov. Disord. doi:10.1002/mds.870120629
- Freedman (2008), Exp. Brain Res. doi:10.1007/s00221-008-1504-8
- Zhang et al. (2017), CVPRW. doi:10.1109/CVPRW.2017.284 (MPIIFaceGaze)
- Zhang et al. (2019), TPAMI. doi:10.1109/TPAMI.2017.2778103
