# 뇌공학적 근거와 보완 기능 (안구운동 해독·수동형 BCI)

> 2026-12-12 웹 통합 안내: 이 문서의 원래 연구용 HMM·화면 좌표 디코더 설명은 실험 모듈에 관한 것입니다. 웹 서비스는 이 값들을 표시·판정에 사용하지 않습니다. 눈 감음·머리 방향·자세 변화·관측 시간 가중 눈 감음 비율만 감독관 참고 정보로 연결했습니다. 실시간 `snapshot()`은 구간을 닫지 않으며, 미검출·긴 전송 공백은 눈 감음/이탈 지속 시간에서 제외합니다. 코드 원안은 이윤지 제공 커밋 e68221b·8292f5d이며 웹 통합 과정에서 결측·종료 처리와 장시간 고정 검출을 보완했습니다.


이 문서는 프로젝트의 판정 방식을 뇌공학·신경과학 연구에 연결하고, 그 근거로 추가한
보조 지표([src/oculomotor.py](../src/oculomotor.py))를 설명합니다. 기존 이탈 판정
([판정 규칙](detection_rules.md))과 설정값은 **바꾸지 않았습니다.** 새 지표는 감독자 검토용
참고값이며 부정행위 판정에 쓰지 않습니다.

## 1. 프로젝트를 뇌공학으로 보는 관점

| 일반 BCI·신경 해독 | 이 프로젝트 |
| --- | --- |
| 신호 획득 (EEG, 피질 전극) | 웹캠 → 얼굴·눈·홍채 랜드마크 (비침습 안구운동 신호) |
| 전처리·특징 추출 | 동공 상대 위치, EAR, 머리 자세, 속도 |
| 디코더 (Kalman, HMM, 분류기) | **추가**: Kalman 평활, HMM 주의 상태 디코더 |
| 개인별 보정 | 5점 보정(기존), **추가**: EAR·머리 정면 기준 |
| 출력 | 이탈 기록 + P(과제 이탈) 보조 지표 |

사용자의 의도적 명령 없이 인지 상태를 추정하는 시스템은 **수동형 BCI(passive BCI)** 로 분류됩니다
[Zander & Kothe 2011]. 안구운동은 상구(superior colliculus)·전두안구야(FEF) 같은 주의 회로의 출력이므로
주의 상태를 비침습으로 읽는 신호로 쓸 수 있습니다 [Engbert & Kliegl 2003; Freedman 2008].

## 2. 기존 설계의 근거

| 설계 | 근거 |
| --- | --- |
| 보정 점이 바뀐 뒤 500 ms 버림 (`SETTLE_MS`) | 고정은 보통 100 ms 이상, 대개 200~400 ms [Salvucci & Goldberg 2000]. 도약 직후 안정 구간을 버리는 것은 표준 처리 |
| 1초보다 긴 이탈만 셈 (`DEPARTURE_SECONDS`) | 한 번의 고정(200~400 ms)보다 충분히 길어 일반적인 시선 이동을 세지 않음 |
| 사람마다 5점 보정 | 웹캠 시선 추정 오차가 크고 개인차가 큼: WebGazer 평균 4.17° [Papoutsaki 2016], 실험실 웹캠 약 172 px(화면의 15%, 3.94°) [Semmelmann & Weigelt 2018] |
| MediaPipe 홍채 랜드마크 | 단안 영상에서 실시간 홍채·동공 위치 추정 [Ablavatski 2020] |
| 판정이 아니라 "의심 정황" 표시 | 자동 감독 도구의 오탐·공정성 문제 [Coghlan 2021; EFF 2021; EDPS] |

## 3. 추가한 보완 기능

| 기능 | 무엇을 보완하나 | 근거 |
| --- | --- | --- |
| EAR 깜빡임 검출 (`BlinkDetector`) | 깜빡임과 "긴 눈 감음"(>500 ms)을 구분. 개인 기준(뜬 눈 EAR × 0.75) | EAR, 임계값 0.2 [Soukupová & Čech 2016]. 깜빡임 순간 배측 주의망↓·기본모드망↑ [Nakano 2013] |
| Kalman 필터 (`KalmanGaze`) | 랜드마크 떨림 평활화, 깜빡임 중 예측, 속도 추정 | 운동피질 BCI의 Kalman 디코더 [Wu et al. 2006] |
| I-DT 고정 검출 (`FixationDetector`) | 고정 수·평균 고정 시간 | 분산 기반 고정 검출, 최소 100 ms [Salvucci & Goldberg 2000] |
| 적응형 도약 검출 (`SaccadeDetector`) | 개인·조명마다 다른 잡음에 맞춘 속도 임계값 | 중앙값 기반 σ × λ 타원 임계값 [Engbert & Kliegl 2003] |
| 머리 자세 (`head_pose`) | 기존 판정의 빈틈: **눈은 가운데 둔 채 머리를 돌리면** 동공 위치는 집중 구역 안에 있음 | 큰 시선 이동은 눈·머리가 함께 움직임 [Freedman 2008] |
| HMM 주의 상태 디코더 (`AttentionStateDecoder`) | 여러 단서(시선·머리·얼굴·눈 감음)를 확률로 통합해 P(과제 이탈)을 연속값으로 제공. `fit_emissions()`로 라벨 데이터 학습 | 수동형 BCI [Zander & Kothe 2011], 시선 기반 마음 방황 검출 [Hutt 2021], 하이브리드 BCI [Pfurtscheller 2010] |
| 이탈 방향 분석 (`DepartureDirectionAnalyzer`) | 생각할 때 시선을 피하는 정상 행동과, 같은 곳을 반복해서 보는 행동을 구분하는 참고 지표 | 어려운 문제를 생각할 때 시선을 피하는 것은 정상이며 수행을 돕는다 [Glenberg 1998; Doherty-Sneddon & Phelps 2005] |

`OculomotorMonitor`가 위 기능을 묶습니다. 실행: `python neuro_preview.py` (먼저 전체 화면 5점 보정을 하고, 이어서 실시간 지표를 표시).
설정: [config/neuro_settings.py](../config/neuro_settings.py). 테스트: `tests/test_oculomotor.py`, `tests/test_neuro_metrics.py`, `tests/test_neuro_preview.py`.

### 왜 "시선 회피 = 부정행위"가 아닌가

Glenberg 등(1998)은 다섯 실험에서 질문이 어려울수록 시선 회피가 늘고, 시선을 피하면 수행이 좋아진다는 것을
보였습니다. Doherty-Sneddon & Phelps(2005)도 시선 회피의 주된 기능이 인지 부하 관리라고 결론지었습니다.
따라서 이탈 횟수만으로는 "열심히 생각하는 응시자"가 의심받을 수 있습니다. 방향 분석과 P(이탈)은 이 오탐을
감독자가 구분하도록 돕는 보조 근거입니다. **방향 분석은 가설 단계이므로 팀 촬영 데이터로 검증하기 전에는
판정 기준에 넣지 않습니다.**

## 3-2. 확장 지표 ([src/neuro_metrics.py](../src/neuro_metrics.py))

| 기능 | 뇌공학적 의미 | 근거 |
| --- | --- | --- |
| 시선 → 화면 좌표 디코더 (`GazeMapper`) | 특징 → 연속 출력 ridge 회귀 = BCI 선형 디코더. **보정 점 하나를 빼고 학습해 그 점을 맞히는 교차검증 오차**로 디코더 품질을 잼 | WebGazer 회귀 [Papoutsaki 2016], Kalman/선형 디코딩 [Wu 2006] |
| 디코더 품질 관문 | 교차검증 오차 > 0.25면 시선 좌표를 "신뢰 불가"로 보고 출력하지 않음 (교차검증으로 성능을 확인한 디코더만 쓰는 원칙) | 오차 기준은 웹캠 정확도 연구 참고 [Semmelmann & Weigelt 2018] |
| 주의 모드 계수 K (`ambient_focal_k`) | K_i = z(고정 시간) − z(다음 도약 크기). K>0 집중(focal), K<0 탐색(ambient). 전체 평균은 정의상 0이므로 **10초 구간별 K**로 흐름을 봄 | [Krejtz 2017] |
| 시선 엔트로피 (`gaze_entropy`) | 집중 구역 3×3 + 구역 밖 1칸. 정지 엔트로피 = 시선 분산, 전이 엔트로피 = 시선 순서의 예측 불가능성(하향식 통제의 효율) | [Shiferaw 2019], 과제 난이도↑ → 엔트로피↓ [Ayala 2023] |
| PERCLOS (`PerclosMeter`) | 최근 1분 동안 눈꺼풀이 80% 이상 감긴 시간 비율. 각성·졸음 지표 → 졸음과 부정행위를 구분 | [Dinges 1998] |
| 비정상성 감시 (`DriftMonitor`) | 머리 각도(±10°)·카메라 거리(±15%)가 5초 넘게 보정 때와 다르면 재보정 권고. BCI 성능 저하의 주원인인 신호 분포 변화 대응 | [Shenoy 2006] |
| 5점 보정 통합 (`NeuroCalibration`, `NeuroSession`) | 기존 `Calibrator`를 그대로 쓰면서 같은 프레임에서 디코더·EAR·머리·거리 기준을 함께 정함 | — |

### 실제 웹캠 실측 (2026-12-02, 640×480, 30 FPS, 응시자 1명)

| 항목 | 결과 |
| --- | --- |
| 처리 속도 | 30.0 FPS 유지 (모든 지표 포함) |
| 5점 보정 | 재시도 0회로 완료, 집중 구역 생성 |
| 깜빡임 | 15~25회/분 |
| 이탈 방향 분석 | 실측 이탈 2~5회를 8방향으로 분류 |
| PERCLOS | 최대 0.004~0.019 (각성 상태) |
| 시선 → 화면 좌표 디코더 | 교차검증 오차 0.58~0.69, 학습 오차 0.41 (화면 0~1 좌표) → **신뢰 불가 판정** |

디코더 결과는 중요한 발견입니다. 웹캠 640×480에서 눈 폭은 30픽셀 정도이고 홍채는 몇 픽셀밖에 움직이지 않아서,
동공 위치만으로는 **화면 좌표를 해독할 정보가 부족**합니다. 기존 설계가 화면 좌표 대신 눈 안 범위(집중 구역)로 판정한 것이
타당하다는 정량 근거이며, `gaze_prediction.py` 도전 목표에는 더 높은 해상도·눈 영상 패치 입력(WebGazer 방식)이 필요합니다.
머리 각도를 입력에 넣으면 오차가 더 커졌는데(0.69), 5점 보정 중 머리가 거의 고정이라 각도가 잡음뿐이었기 때문이며
`GAZE_MAP_USE_HEAD = False`를 기본값으로 둔 이유입니다.

## 4. 웹캠으로 할 수 없는 것 (한계)

- **동공 지름(pupillometry)**: 동공 크기는 청반(LC) 활동과 각성을 반영하지만 [Joshi 2016; Mathôt 2018],
  MediaPipe는 홍채 위치를 주며 동공 지름은 적외선 카메라가 필요합니다.
- **미세도약(microsaccade)**: 수백 Hz 이상의 샘플링이 필요합니다. 30 FPS에서는 큰 도약만 셉니다.
- **HMM 확률값**: 현재 값은 문헌 기반 사전값입니다. 라벨이 붙은 촬영 데이터로 `fit_emissions()`를 실행해야 합니다.
- 시선 데이터는 건강·성향 등 민감한 정보를 드러낼 수 있으므로 [Kröger 2020] 원시 시계열을 저장하지 않고 요약값만 씁니다.
  정신적 프라이버시 원칙 [Ienca & Andorno 2017].

## 5. 확장 방향 (하이브리드 BCI)

1. **EEG 추가**: 저가 EEG 헤드셋(예: 4~8채널)의 후두부 알파파 파워를 HMM 관측에 추가하면 시선 + 뇌파 하이브리드 BCI가 됩니다
   [Pfurtscheller 2010; Wolpaw 2000].
2. **데이터 기반 디코더**: 팀원 촬영 영상에 "화면 밖을 봄" 라벨을 붙여 `fit_emissions()`로 관측 확률을 추정하고,
   응시자 단위 교차검증으로 평가합니다 (`training/evaluate.py` TODO와 연결).
3. **화면 좌표 추정**: `gaze_prediction.py`의 도전 목표에 Kalman 출력을 입력으로 쓰면 좌표 떨림이 줄어듭니다.

## 참고문헌 (원문 링크)

PDF 링크는 2026-12-02에 실제로 내려받아 PDF임을 확인했습니다. "논문 페이지"는 무료 전문 페이지, "DOI"는 유료일 수 있는 출판사 페이지입니다.

1. Salvucci & Goldberg (2000). Identifying fixations and saccades in eye-tracking protocols. ETRA. [PDF](https://www.cs.drexel.edu/~dds26/publications/Salvucci-ETRA00.pdf)
2. Engbert & Kliegl (2003). Microsaccades uncover the orientation of covert attention. Vision Research 43. [DOI](https://doi.org/10.1016/S0042-6989(03)00084-1)
3. Soukupová & Čech (2016). Real-time eye blink detection using facial landmarks. CVWW. [PDF](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
4. Nakano et al. (2013). Blink-related momentary activation of the default mode network while viewing videos. PNAS 110(2). [논문 페이지(PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3545766/)
5. Glenberg, Schroeder & Robertson (1998). Averting the gaze disengages the environment and facilitates remembering. Memory & Cognition 26(4). [PDF](https://link.springer.com/content/pdf/10.3758/BF03211385.pdf)
6. Doherty-Sneddon & Phelps (2005). Gaze aversion: A response to cognitive or social difficulty? Memory & Cognition 33(4). [PDF](https://link.springer.com/content/pdf/10.3758/BF03195338.pdf)
7. Wu et al. (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. Neural Computation 18. [PDF](https://www.dam.brown.edu/people/elie/papers/Wu%20et%20al%20Neural%20Comp%2006.pdf)
8. Wolpaw, McFarland & Vaughan (2000). Brain–computer interface research at the Wadsworth Center. IEEE Trans. Rehab. Eng. 8(2). [PDF](https://cs.hmc.edu/~keller/eeg/Wolpaw.pdf)
9. Pfurtscheller et al. (2010). The hybrid BCI. Frontiers in Neuroscience 4. [PDF](https://www.frontiersin.org/articles/10.3389/fnpro.2010.00003/pdf)
10. Zander & Kothe (2011). Towards passive brain–computer interfaces. J. Neural Eng. 8. [DOI](https://doi.org/10.1088/1741-2560/8/2/025005)
11. Freedman (2008). Coordination of the eyes and head during visual orienting. Exp. Brain Res. 190. [논문 페이지(PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605952/)
12. Joshi, Li, Kalwani & Gold (2016). Relationships between pupil diameter and neuronal activity in the locus coeruleus, colliculi, and cingulate cortex. Neuron 89. [PDF](https://www.cnbc.cmu.edu/braingroup/papers/Joshi_etal_2016.pdf)
13. Mathôt (2018). Pupillometry: Psychology, physiology, and function. Journal of Cognition 1(1). [논문 페이지(오픈 액세스)](https://doi.org/10.5334/joc.18)
14. Ablavatski et al. (2020). Real-time pupil tracking from monocular video for digital puppetry. arXiv:2006.11341. [PDF](https://arxiv.org/pdf/2006.11341)
15. Papoutsaki et al. (2016). WebGazer: Scalable webcam eye tracking using user interactions. IJCAI. [PDF](https://jeffhuang.com/papers/WebGazer_IJCAI16.pdf)
16. Semmelmann & Weigelt (2018). Online webcam-based eye tracking in cognitive science: A first look. Behav. Res. Methods 50. [PDF](https://link.springer.com/content/pdf/10.3758/s13428-017-0913-7.pdf)
17. Hutt, Krasich, Brockmole & D'Mello (2021). Breaking out of the lab: Mitigating mind wandering with gaze-based attention-aware technology in classrooms. CHI. [PDF](https://par.nsf.gov/servlets/purl/10284389)
18. Coghlan, Miller & Paterson (2021). Good proctor or "Big Brother"? Ethics of online exam supervision technologies. Philosophy & Technology. [PDF(arXiv)](https://arxiv.org/pdf/2011.07647)
19. Kröger, Lutz & Müller (2020). What does your gaze reveal about you? On the privacy implications of eye tracking. IFIP AICT 576. [PDF](https://link.springer.com/content/pdf/10.1007/978-3-030-42504-3_15.pdf)
20. Ienca & Andorno (2017). Towards new human rights in the age of neuroscience and neurotechnology. Life Sciences, Society and Policy 13. [PDF](https://lsspjournal.biomedcentral.com/track/pdf/10.1186/s40504-017-0050-1)

21. Krejtz, Çöltekin, Duchowski & Niedzielska (2017). Using coefficient K to distinguish ambient/focal visual attention during cartographic tasks. Journal of Eye Movement Research 10(2):3. [PDF](https://bop.unibe.ch/JEMR/article/download/3604/pdf-10-2-3)
22. Shiferaw, Downey & Crewther (2019). A review of gaze entropy as a measure of visual scanning efficiency. Neurosci. Biobehav. Rev. 96. [DOI](https://doi.org/10.1016/j.neubiorev.2018.12.007)
23. Ayala et al. (2023). The effects of task difficulty on gaze behaviour during landing with visual flight rules in low-time pilots. Journal of Eye Movement Research 16(1):3. [PDF](https://bop.unibe.ch/JEMR/article/download/8828/12522)
24. Dinges et al. (1998). Evaluation of techniques for ocular measurement as an index of fatigue and the basis for alertness management (PERCLOS). NHTSA DOT HS 808 762. [보고서 페이지](https://rosap.ntl.bts.gov/view/dot/2518)
25. Shenoy, Krauledat, Blankertz, Rao & Müller (2006). Towards adaptive classification for BCI. J. Neural Eng. 3, R13–R23. [PDF](https://homes.cs.washington.edu/~rao/neng-bci06.pdf)

기사·기관 자료

- EFF (2021). A long overdue reckoning for online proctoring companies may finally be here. [기사](https://www.eff.org/deeplinks/2021/06/long-overdue-reckoning-online-proctoring-companies-may-finally-be-here)
- EDPS (유럽 데이터보호감독관) TechSonar: Automated proctoring. [자료](https://www.edps.europa.eu/data-protection/technology-monitoring/techsonar/automated-proctoring_en)
- University of Melbourne (Coghlan, Miller, Paterson). Unis are using artificial intelligence to keep students sitting exams honest. [기사](https://findanexpert.unimelb.edu.au/news/33842-unis-are-using-artificial-intelligence-to-keep-students-sitting-exams-honest.-but-this-creates-its-own--problems)
