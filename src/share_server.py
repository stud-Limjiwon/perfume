"""PC의 웹 서버와 Cloudflare Quick Tunnel을 함께 실행하고 종료한다."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time
from urllib.request import Request, urlopen

from config.settings import PROJECT_ROOT

RELEASE_API = "https://api.github.com/repos/cloudflare/cloudflared/releases/latest"
ASSET_NAME = "cloudflared-windows-amd64.exe"
PUBLIC_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com(?=[\s/|]|$)")


class ShareError(RuntimeError):
    """서버를 공개하기 전에 또는 공유 연결 중 발생한 실행 오류."""


def fetch(url):
    return urlopen(
        Request(url, headers={"User-Agent": "online-exam-local-server"}), timeout=30
    )


def cloudflared_executable(explicit=None):
    """설치된 실행 파일을 우선 사용하고, 없으면 공식 Windows 배포본을 검증해 보관한다."""
    if explicit is not None:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise ShareError(f"cloudflared 파일이 없습니다: {path}")
        return path
    installed = shutil.which("cloudflared")
    if installed:
        return Path(installed)
    directory = PROJECT_ROOT / "logs" / "tools"
    target = directory / ASSET_NAME
    if target.is_file():
        return target
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise ShareError(
            "이 환경에서는 cloudflared를 직접 설치하고 --cloudflared-path로 지정하세요."
        )
    print("최초 실행: Cloudflare 공식 Windows 실행 파일을 내려받습니다.", flush=True)
    with fetch(RELEASE_API) as response:
        release = json.loads(response.read(2_000_000))
    asset = next(
        (item for item in release.get("assets", []) if item.get("name") == ASSET_NAME),
        None,
    )
    if not asset:
        raise ShareError("공식 릴리스에서 Windows 실행 파일을 찾지 못했습니다.")
    digest = asset.get("digest") or ""
    url = asset.get("browser_download_url", "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or not url.startswith(
        "https://github.com/cloudflare/cloudflared/releases/download/"
    ):
        raise ShareError(
            "공식 다운로드 주소 또는 SHA-256 검증 정보를 확인할 수 없습니다."
        )
    directory.mkdir(parents=True, exist_ok=True)
    partial = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=directory, suffix=".download", delete=False
        ) as file:
            partial = Path(file.name)
            checksum = hashlib.sha256()
            size = 0
            with fetch(url) as response:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 150_000_000:
                        raise ShareError("cloudflared 다운로드 크기 제한을 넘었습니다.")
                    checksum.update(chunk)
                    file.write(chunk)
        if size != asset.get("size") or checksum.hexdigest() != digest.removeprefix(
            "sha256:"
        ):
            raise ShareError(
                "cloudflared 다운로드 검증에 실패했습니다. 다시 실행하세요."
            )
        # Windows rename은 기존 파일을 덮어쓰지 않는다. 다른 실행이 먼저 설치했다면 보존한다.
        try:
            partial.rename(target)
        except FileExistsError:
            pass
        print(f"cloudflared 준비 완료: {release.get('tag_name', '')}", flush=True)
        return target
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


class QuickTunnel:
    def __init__(self, executable, port):
        self.executable = executable
        self.port = port
        self.process = None
        self.reader = None
        self.url = None
        self.connected = Event()
        self.lines = deque(maxlen=12)

    def start(self):
        self.process = subprocess.Popen(
            [
                str(self.executable),
                "tunnel",
                "--url",
                f"http://127.0.0.1:{self.port}",
                "--protocol",
                "http2",
                "--no-autoupdate",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.append(line.rstrip())
            match = PUBLIC_URL.search(line)
            if match:
                self.url = match.group(0)
            if "Registered tunnel connection" in line:
                self.connected.set()

    def wait_ready(self, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ShareError(
                    "Cloudflare 연결이 종료되었습니다.\n" + "\n".join(self.lines)
                )
            if self.url and self.connected.is_set():
                return self.url
            time.sleep(0.1)
        raise ShareError(
            "Cloudflare 연결 시간이 초과되었습니다. 인터넷 연결을 확인하세요.\n"
            + "\n".join(self.lines)
        )

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            if self.reader:
                self.reader.join(timeout=2)
            if self.process.stdout:
                self.process.stdout.close()


def run_shared(app, port=8000, executable=None):
    """서버는 루프백에만 바인딩하고 cloudflared가 전달하는 HTTPS 정보를 사용한다."""
    import uvicorn

    server = None
    worker = None
    tunnel = None
    try:
        binary = cloudflared_executable(executable)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                proxy_headers=True,
                forwarded_allow_ips="127.0.0.1",
                ws_max_size=400_000,
                access_log=False,
                timeout_graceful_shutdown=5,
            )
        )
        errors = []

        def serve():
            try:
                server.run()
            except (Exception, SystemExit) as exc:
                errors.append(exc)

        worker = Thread(target=serve, daemon=True)
        worker.start()
        deadline = time.monotonic() + 20
        while not server.started:
            if not worker.is_alive() or time.monotonic() >= deadline:
                raise ShareError(
                    f"웹 서버를 시작하지 못했습니다. 포트 {port} 사용 여부를 확인하세요. "
                    + " ".join(map(str, errors))
                )
            time.sleep(0.1)
        tunnel = QuickTunnel(binary, port)
        tunnel.start()
        print("Cloudflare 임시 접속 주소를 준비하고 있습니다...", flush=True)
        url = tunnel.wait_ready()
        print(
            f"\n공유 주소: {url}\n감독관과 응시자 모두 위 주소로 접속하세요.\n감독관이 개설한 시험의 시험번호와 응시 비밀번호를 전달하세요.\n이 터미널과 PC를 켜두세요. 종료: Ctrl+C\n",
            flush=True,
        )
        while worker.is_alive():
            if tunnel.process.poll() is not None:
                raise ShareError(
                    "공유 연결이 종료되어 웹 서버도 종료합니다. 다시 실행하면 새 주소가 생성됩니다."
                )
            time.sleep(0.25)
        raise ShareError("웹 서버가 중단되어 공유 연결을 종료합니다.")
    except KeyboardInterrupt:
        print("\n공유 서버를 종료합니다.", flush=True)
        return 0
    except (OSError, ValueError, ShareError) as exc:
        print(f"공유 실행 실패: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        try:
            if tunnel:
                tunnel.stop()
        finally:
            if server:
                server.should_exit = True
            if worker:
                worker.join(timeout=12)
                if worker.is_alive():
                    server.force_exit = True
                    worker.join(timeout=2)
