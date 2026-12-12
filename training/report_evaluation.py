"""실측 결과를 포스터용 표·그래프로 내보낸다. 원본 얼굴 영상은 포함하지 않는다."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.settings import PROJECT_ROOT


def percent(value):
    return "미측정" if value is None else f"{100 * value:.2f}%"


def export(result, manifest_path, output, hardware=None):
    result = Path(result)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("기존 보고서를 덮어쓰지 않습니다.")
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if (
        len(manifest["samples"]) != summary["overall"]["n"]
        or manifest["seed"] != summary["seed"]
        or manifest["per_person"] != summary["per_person"]
    ):
        raise ValueError("평가 결과와 표본 명세가 일치하지 않습니다.")
    selected = [
        dict(
            image=s["image"],
            subject=s["subject"],
            rotation=s["rotation"],
            sha256=manifest["sha256"][s["image"]],
        )
        for s in manifest["samples"]
    ]
    provenance = dict(
        dataset_doi=manifest["doi"],
        source_file_id=198951,
        source_archive_md5=manifest["source_file_md5"],
        whole_archive_md5_verified=False,
        selected_member_integrity="ZIP CRC32 and recorded SHA-256",
        selection_sha256=hashlib.sha256(
            json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        evaluator_sha256_at_export=hashlib.sha256(
            (PROJECT_ROOT / "training/evaluate.py").read_bytes()
        ).hexdigest(),
        hardware=hardware or summary["environment"]["processor"],
    )
    summary["provenance"] = provenance
    for file in ("by_pose.csv", "by_subject.csv"):
        shutil.copyfile(result / file, output / file)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plt.rcParams.update(
        {
            "font.family": "Malgun Gothic",
            "axes.unicode_minus": False,
            "font.size": 10,
            "svg.fonttype": "none",
        }
    )
    groups = summary["by_pose"]
    total = summary["overall"]
    tail = groups[-1]
    sample_label = f"{total['participants']}명 × 최대 {summary['per_person']}장 · Seed {summary['seed']}"
    failures = [g for g in summary["by_subject"] if g["face_detected_count"] < g["n"]]
    failure_detail = (
        "; ".join(
            f"{g['subject']}: {g['face_detected_count']}/{g['n']}장 검출"
            for g in failures
        )
        or "없음"
    )
    labels = [f"{g['group']}\nN={g['n']}, {g['participants']}명" for g in groups]
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    a = axes[0]
    bars = a.bar(
        x,
        [100 * g["face_detected_rate"] if g["n"] else 0 for g in groups],
        color="#526773",
        width=0.56,
    )
    a.set_ylim(0, 110)
    a.set_yticks(range(0, 101, 20))
    a.set_ylabel("얼굴 검출률 (%)")
    a.set_xticks(x, labels)
    for bar, g in zip(bars, groups):
        a.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.4,
            percent(g["face_detected_rate"]),
            ha="center",
            fontsize=10,
        )
    a.set_title("(a) 머리 자세 구간별 검출 반환률")
    with (result / "per_image.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    data = [
        [
            float(r["eye_corner_nme"]) * 100
            for r in rows
            if r["pose_bin"] == g["group"] and r["eye_corner_nme"]
        ]
        for g in groups
    ]
    b = axes[1]
    boxes = b.boxplot(
        data,
        tick_labels=[
            f"{g['group']}\n오차 계산 n={g['eye_corner_nme_n']}" for g in groups
        ],
        showmeans=True,
        patch_artist=True,
        meanprops=dict(
            marker="D",
            markerfacecolor="#263640",
            markeredgecolor="#263640",
            markersize=4,
        ),
        flierprops=dict(marker=".", markersize=3, alpha=0.5),
    )
    for box in boxes["boxes"]:
        box.set_facecolor("#dfe5e5")
    b.set_ylabel("눈꼬리 NME (%; 양눈 중점 거리 기준)")
    b.set_ylim(bottom=0)
    b.set_title("(b) 4개 눈꼬리 위치 오차 분포")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    fig.suptitle(f"MPIIFaceGaze 독립 정지영상 평가 · {sample_label}", fontsize=14)
    fig.supxlabel(
        f"주석의 추정 머리 자세 기준 |yaw| · ≥30° 구간 {tail['n']}장/{tail['participants']}명"
        + (" (소표본)" if tail["n"] < 100 else ""),
        fontsize=9,
    )
    fig.savefig(output / "poster_charts.png", dpi=300)
    fig.savefig(output / "poster_charts.svg")
    plt.close(fig)
    table = [
        "| 제공 자세 라벨 | 영상 수 / 참가자 수 | 얼굴 검출 | 홍채 중심 좌표 반환률 | 동공 특징 산출률 | 눈꼬리 평균 NME |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in groups:
        table.append(
            f"| {g['group']} | {g['n']}장 / {g['participants']}명 | {g['face_detected_count']}/{g['n']} ({percent(g['face_detected_rate'])}) | {percent(g['iris_centers_available_rate'])} | {percent(g['pupil_feature_available_rate'])} | {percent(g['eye_corner_nme_mean'])} (n={g['eye_corner_nme_n']}) |"
        )
    table.append(
        f"| 전체 | {total['n']}장 / {total['participants']}명 | {total['face_detected_count']}/{total['n']} ({percent(total['face_detected_rate'])}) | {percent(total['iris_centers_available_rate'])} | {percent(total['pupil_feature_available_rate'])} | {percent(total['eye_corner_nme_mean'])} (n={total['eye_corner_nme_n']}) |"
    )
    caption = f"""포스터에 넣을 수 있는 실측 문장

MPIIFaceGaze의 참가자 {total["participants"]}명에게서 고정 난수(seed={summary["seed"]})로 최대 {summary["per_person"]}장씩 총 {total["n"]:,}장을 선정해 기존 MediaPipe Face Landmarker 가중치를 평가하였다. 전체 얼굴 검출률은 {percent(total["face_detected_rate"])} ({total["face_detected_count"]}/{total["n"]}), 홍채 중심 좌표 반환률은 {percent(total["iris_centers_available_rate"])}였다. 주석이 대응되는 검출 성공 {total["eye_corner_nme_n"]}장에 대한 4개 눈꼬리 평균 NME는 {percent(total["eye_corner_nme_mean"])}, 중앙값 {percent(total["eye_corner_nme_median"])}였다. CPU 단일 영상 추론의 평균 시간은 {total["inference_ms_mean"]:.2f}ms, 95백분위 시간은 {total["inference_ms_p95"]:.2f}ms였다.

반드시 함께 표기할 한계
- 검출률은 얼굴/좌표 반환 여부이며 시선 방향 정확도나 부정행위 판정 정확도가 아니다.
- NME는 양눈 중점 거리로 정규화한 눈꼬리 위치 오차다. 동공 중심 정답 오차가 아니다.
- 30도 이상은 {tail["n"]}장·{tail["participants"]}명으로, 해당 구간의 {percent(tail["face_detected_rate"])}를 일반 성능으로 해석하지 않는다.
- 원본 얼굴의 배경이 가려진 정지영상이며, 실제 조명·보정·시간 기반 이탈·네트워크 성능을 대신하지 않는다.
- IMAGE 모드로 독립 사진을 평가했다. 웹 서비스의 VIDEO 추적 상태나 통신 처리량을 측정한 것이 아니다.

출처: Bulling, Andreas (2023), MPIIFaceGaze, DaRUS V1, DOI:10.18419/DARUS-3240, CC BY-NC-SA 4.0.
관련 논문: Zhang, Sugano, Fritz, Bulling (2017), It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation, CVPRW. DOI:10.1109/CVPRW.2017.284.
"""
    (output / "poster_text.txt").write_text(caption, encoding="utf-8")
    report = rf"""# 공개 데이터셋 기반 얼굴·홍채 검출 평가

현재 시연용 서비스와 분리해 수행한 **실제 공개 영상** 평가입니다. 합성 랜드마크 테스트가 아닙니다. 모델 학습·가중치 변경은 하지 않았습니다. 자동 테스트 통과 수와 본 평가 수치는 구분합니다.

## 표본과 방법

- 데이터셋: MPIIFaceGaze, DaRUS V1. 제공된 {manifest["unique_images"]:,}개 영상 중 {total["participants"]}명에게서 최대 {summary["per_person"]}장씩, 총 {total["n"]:,}장을 seed={summary["seed"]}로 무작위 선정했습니다. 검출 결과를 본 뒤 표본을 바꾸거나 실패를 제거하지 않았습니다.
- 입력: 원본 얼굴 영상. 종횡비를 유지해 최대 640×480으로 축소했습니다. 데이터셋 자체가 얼굴 영역 밖 배경을 가린 영상입니다.
- 모델 SHA-256: `{summary["model_sha256"]}`. 프로젝트와 동일한 float16 가중치, CPU, 얼굴 1명, 검출·존재 임계값 0.5를 사용했습니다.
- 사진 사이에 추적 상태가 섞이지 않도록 IMAGE 모드로 평가했습니다. 실제 웹 서비스는 VIDEO 모드입니다.
- 자세 구간: 제공된 **추정** 3D head rotation의 Rodrigues 행렬에서 `abs(atan2(R[0,2],R[2,2]))`를 도로 변환했습니다. 실제 머리 각도를 독립 장비로 측정한 정답은 아닙니다.
- 눈꼬리 NME: 주석의 4개 눈꼬리와 MediaPipe 33·133·362·263번을 x좌표 순으로 대응. 평균 거리 오차를 주석의 두 눈 중점 거리로 나눕니다. 검출 성공·유효 주석 영상에서만 계산하며 그 분모를 표시합니다.
- 배포된 28열 주석에는 대응하는 동공 정답 좌표 열이 없으므로 **동공 중심 오차는 미측정**입니다. 현재 웹 시스템의 3D 시선 각도·화면 좌표 추정 정확도도 미측정입니다.
- 처리 시간: 첫 영상으로 3회 워밍업 후 RGB 변환+CPU 모델 추론만 측정했습니다. 디스크 읽기·리사이즈·특징 계산·통신은 제외합니다. 웹 FPS로 해석하지 않습니다.
- 환경: {provenance["hardware"]}. Python {summary["environment"]["python"]}, MediaPipe {summary["environment"]["mediapipe"]}, OpenCV {summary["environment"]["opencv"]}.

## 결과

{chr(10).join(table)}

- 검출 실패: {total["n"] - total["face_detected_count"]}장. 실패가 있는 참가자별 결과: {failure_detail}.
- 눈꼬리 NME 중앙값: {percent(total["eye_corner_nme_median"])}, 95백분위: {percent(total["eye_corner_nme_p95"])}.
- 추론 시간 평균 {total["inference_ms_mean"]:.2f}ms, 중앙값 {total["inference_ms_median"]:.2f}ms, 95백분위 {total["inference_ms_p95"]:.2f}ms.
- 홍채 중심 좌표가 {total["iris_centers_available_count"]}장, 동공 상대 위치 특징이 {total["pupil_feature_available_count"]}장에서 반환되었습니다. 얼굴 검출률과 홍채 좌표 반환률은 독립적인 정확도 측정이 아닙니다.

![포스터용 평가 그래프](poster_charts.png)

상자: 25~75백분위, 가로선: 중앙값, 마름모: 평균, 수염: 사분위 범위의 1.5배 이내 값, 점: 범위 밖 관측값입니다.

## 해석과 한계

1. {percent(total["face_detected_rate"])}는 선택된 영상의 검출 반환률이며 시선 방향을 맞힌 정확도가 아닙니다. NME {percent(total["eye_corner_nme_mean"])}를 100%에서 빼 정확도로 바꾸어 쓰지 않습니다.
2. ≥30°는 {tail["n"]}장·{tail["participants"]}명입니다. 각도별 참가자 구성이 달라 머리 각도만의 인과적 영향·통계적 우열을 주장할 수 없습니다.
3. 모든 표본에 얼굴이 있으므로 얼굴이 없는 영상의 오검출률은 평가하지 않았습니다. 보정·이탈 사건·깜빡임·실시간 서버 품질은 실제 사람 테스트를 별도로 유지합니다.
4. 공개 배포본의 눈꼬리 주석은 반자동 검출 뒤 사람이 확인한 좌표이며, 자세 라벨은 모델 추정값입니다. 정규화나 반전은 추가하지 않고 원본 영상 좌표에 크기 배율만 적용했습니다.
5. 표본은 각 참가자에서 무작위 선정한 일부이며 전체 데이터셋 공식 벤치마크 결과나 극단적인 모든 머리 자세에 대한 보장이 아닙니다.

## 재현

```powershell
cd C:\perfume
.\.venv\Scripts\python.exe -m training.mpiifacegaze_data --per-person 100 --seed 42 --workers 4
.\.venv\Scripts\python.exe -m training.evaluate --output logs/mpiifacegaze-evaluation-repeat
.\.venv\Scripts\python.exe -m training.report_evaluation --result logs/mpiifacegaze-evaluation-repeat --output logs/mpiifacegaze-report-repeat
```

준비 단계는 공식 ZIP을 HTTP Range로 읽어 선택한 멤버만 CRC32로 확인하고 SHA-256을 기록합니다. 전체 957,192,215바이트 ZIP의 MD5를 다운로드 검증한 것으로 표시하지 않습니다. 대학 저장소의 파일 ID는 198951, 공식 전체 MD5는 `{manifest["source_file_md5"]}`입니다. 표본·모델·보고서 작성 시점 평가기 해시는 `summary.json`에 있습니다. 원본 영상과 개별 영상 결과는 Git 제외 경로에 보관합니다.

## 출처와 이용 조건

- [MPIIFaceGaze 공식 소개](https://www.collaborative-ai.org/research/datasets/MPIIFaceGaze/)
- Bulling, Andreas (2023), MPIIFaceGaze, DaRUS, V1. [DOI:10.18419/DARUS-3240](https://doi.org/10.18419/DARUS-3240). 데이터셋은 CC BY-NC-SA 4.0, 비상업적 연구 용도입니다. 본 자료는 비상업적 수업 프로젝트의 평가 결과이며 출처를 함께 표기합니다.
- Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2017), It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation, CVPRW. [DOI:10.1109/CVPRW.2017.284](https://doi.org/10.1109/CVPRW.2017.284).

포스터 제작에는 `poster_charts.png` 또는 SVG와 `poster_text.txt`를 사용하고, 실제 사람 결과와 본 정지영상 평가를 별도 항목으로 배치합니다.
"""
    (output / "README.md").write_text(report, encoding="utf-8")
    print("REPORT", output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result",
        type=Path,
        default=PROJECT_ROOT / "logs/mpiifacegaze-evaluation-seed42",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data/raw/MPIIFaceGaze/subset-100-seed42/manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs/evaluation/mpiifacegaze-seed42",
    )
    parser.add_argument(
        "--hardware",
        help="이 결과를 실제 측정한 하드웨어 설명 (생략 시 결과의 processor 사용)",
    )
    args = parser.parse_args()
    export(args.result, args.manifest, args.output, args.hardware)


if __name__ == "__main__":
    main()
