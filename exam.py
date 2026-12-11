"""웹 시험 서비스 진입점. 기존 Tkinter 화면은 --desktop으로 실행한다."""

import argparse
import os
from pathlib import Path

from config.settings import FACE_LANDMARKER_MODEL


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="온라인 시험 감독 시스템")
    parser.add_argument("--desktop", action="store_true", help="기존 Tkinter 화면 실행")
    parser.add_argument("--model-path", type=Path, default=FACE_LANDMARKER_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--share",
        action="store_true",
        help="Cloudflare 무료 임시 주소로 외부 접속 허용",
    )
    parser.add_argument(
        "--cloudflared-path", type=Path, help="별도로 설치한 cloudflared 실행 파일 경로"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("포트는 1~65535 사이의 숫자여야 합니다.")
    if args.share and (args.desktop or args.host != "127.0.0.1"):
        parser.error(
            "--share는 기본 호스트(127.0.0.1)의 웹 서버에서만 사용할 수 있습니다."
        )
    if args.cloudflared_path and not args.share:
        parser.error("--cloudflared-path는 --share와 함께 사용하세요.")
    if args.share and not args.model_path.is_file():
        parser.error("Face Landmarker 모델이 없습니다. docs/landmarks.md를 확인하세요.")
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

    app = create_app(
        detector_factory=lambda: FaceLandmarkDetector(args.model_path),
        secure_cookies=True if args.share else None,
    )
    if args.share:
        from src.share_server import run_shared

        return run_shared(app, args.port, args.cloudflared_path)
    print(
        f"온라인 시험 감독 시스템: http://{args.host}:{args.port} (Ctrl+C로 종료)",
        flush=True,
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws_max_size=400_000,
        access_log=False,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
