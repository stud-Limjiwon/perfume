"""실제 사람·카메라를 사용하지 않고 시연 PC의 실행 준비를 확인한다."""

import importlib
import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import sys

from config.settings import FACE_LANDMARKER_MODEL, PROJECT_ROOT


def main():
    errors = []
    print("온라인 시험 감독 시스템 - 시연 전 점검")
    if sys.version_info[:2] != (3, 12):
        errors.append("Python 3.12로 실행하세요.")
    print(f"Python {sys.version.split()[0]} / {sys.executable}")
    for name in (
        "cv2",
        "mediapipe",
        "numpy",
        "fastapi",
        "uvicorn",
        "websockets",
        "httpx",
        "PIL",
    ):
        try:
            importlib.import_module(name)
            print(f"[통과] {name}")
        except (ImportError, OSError) as exc:
            errors.append(f"{name}: {exc}")
    try:
        from src.landmarks import FaceLandmarkDetector

        detector = FaceLandmarkDetector(FACE_LANDMARKER_MODEL)
        detector.close()
        print("[통과] Face Landmarker 모델 생성·해제 (웹캠 미사용)")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        errors.append(f"모델 준비: {exc}; docs/landmarks.md 참고")
    binary = shutil.which("cloudflared") or str(
        PROJECT_ROOT / "logs/tools/cloudflared-windows-amd64.exe"
    )
    if Path(binary).is_file():
        try:
            result = subprocess.run(
                [binary, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            print("[통과] " + result.stdout.strip())
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"Cloudflare 실행 파일: {exc}")
    else:
        print("[안내] --share 최초 실행 때 cloudflared 공식 배포본을 준비합니다.")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.returncode:
        errors.append(result.stdout + result.stderr)
    else:
        print("[통과] 패키지 의존성")
    for error in errors:
        print("[확인 필요] " + error)
    print("실제 사람·다른 PC의 카메라·시연 장소 네트워크는 별도 테스트 항목입니다.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
