"""웹 시험 서비스 진입점. 기존 Tkinter 화면은 --desktop으로 실행한다."""

import argparse
import os
from pathlib import Path

from config.settings import FACE_LANDMARKER_MODEL


def main() -> int:
    parser = argparse.ArgumentParser(description="Perfume 웹 시험 서비스")
    parser.add_argument("--desktop", action="store_true", help="기존 Tkinter 화면 실행")
    parser.add_argument("--model-path", type=Path, default=FACE_LANDMARKER_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.desktop:
        from src.exam_app import run

        return run(args.model_path)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get(
        "PERFUME_SERVER_SECRET"
    ):
        parser.error(
            "외부 접속 서버는 PERFUME_SERVER_SECRET를 비밀 저장소에서 설정해야 합니다. docs/web_service.md를 참고하세요."
        )
    import uvicorn
    from src.landmarks import FaceLandmarkDetector
    from src.web_app import create_app

    app = create_app(detector_factory=lambda: FaceLandmarkDetector(args.model_path))
    print(f"Perfume: http://{args.host}:{args.port} (Ctrl+C로 종료)", flush=True)
    uvicorn.run(
        app, host=args.host, port=args.port, ws_max_size=400_000, access_log=False
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
