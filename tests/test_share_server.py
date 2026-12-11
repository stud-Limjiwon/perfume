"""무료 공유 실행의 설치 검증·포트 충돌·중단 시 정리와 CLI 제한을 확인한다."""

from io import BytesIO
import hashlib
import json
from pathlib import Path
import socket
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import FastAPI
import pytest

import exam
from src import share_server as share


def download_fixture(monkeypatch, tmp_path, checksum=None):
    payload = b"MZ-test-cloudflared"
    url = (
        "https://github.com/cloudflare/cloudflared/releases/download/test/"
        + share.ASSET_NAME
    )
    metadata = {
        "tag_name": "test",
        "assets": [
            {
                "name": share.ASSET_NAME,
                "size": len(payload),
                "digest": "sha256:" + (checksum or hashlib.sha256(payload).hexdigest()),
                "browser_download_url": url,
            }
        ],
    }
    monkeypatch.setattr(share, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(share.shutil, "which", lambda _: None)
    monkeypatch.setattr(share.sys, "platform", "win32")
    monkeypatch.setattr(share.platform, "machine", lambda: "AMD64")
    fetch = Mock(
        side_effect=lambda target: BytesIO(
            json.dumps(metadata).encode() if target == share.RELEASE_API else payload
        )
    )
    monkeypatch.setattr(share, "fetch", fetch)
    return payload, fetch


def test_download_is_verified_and_reused(monkeypatch, tmp_path):
    payload, fetch = download_fixture(monkeypatch, tmp_path)
    binary = share.cloudflared_executable()
    assert binary.read_bytes() == payload
    assert binary.is_relative_to(tmp_path / "logs" / "tools")
    assert share.cloudflared_executable() == binary
    assert fetch.call_count == 2
    assert not list(binary.parent.glob("*.download"))


def test_bad_download_is_removed(monkeypatch, tmp_path):
    download_fixture(monkeypatch, tmp_path, "0" * 64)
    with pytest.raises(share.ShareError, match="검증에 실패"):
        share.cloudflared_executable()
    assert not list((tmp_path / "logs" / "tools").iterdir())


def test_explicit_binary_is_preserved_and_missing_path_fails(tmp_path):
    binary = tmp_path / "custom.exe"
    binary.write_bytes(b"existing")
    assert share.cloudflared_executable(binary) == binary
    assert binary.read_bytes() == b"existing"
    with pytest.raises(share.ShareError, match="파일이 없습니다"):
        share.cloudflared_executable(tmp_path / "missing.exe")


def test_tunnel_output_requires_official_url_and_registered_connection():
    tunnel = share.QuickTunnel(Path("unused"), 8000)
    tunnel.process = SimpleNamespace(
        stdout=iter(
            [
                "https://wrong.trycloudflare.com.evil.test\n",
                "https://valid-test.trycloudflare.com |\n",
                "Registered tunnel connection connIndex=0\n",
            ]
        ),
        poll=lambda: None,
    )
    tunnel._read()
    assert tunnel.wait_ready(timeout=1) == "https://valid-test.trycloudflare.com"
    assert tunnel.connected.is_set()


def test_tunnel_without_connection_fails():
    tunnel = share.QuickTunnel(Path("unused"), 8000)
    tunnel.process = SimpleNamespace(poll=lambda: None)
    tunnel.url = "https://valid-test.trycloudflare.com"
    with pytest.raises(share.ShareError, match="시간이 초과"):
        tunnel.wait_ready(timeout=0)


@pytest.mark.parametrize(
    "failure,code", [(share.ShareError("network failure"), 1), (KeyboardInterrupt(), 0)]
)
def test_startup_failure_and_ctrl_c_stop_server_and_tunnel(monkeypatch, failure, code):
    stopped = Event()
    servers = []

    class Server:
        def __init__(self, config):
            self.config = config
            self.started = False
            self.should_exit = False
            servers.append(self)

        def run(self):
            self.started = True
            while not self.should_exit:
                stopped.wait(0.01)
            stopped.set()

    tunnel = Mock()
    tunnel.wait_ready.side_effect = failure
    monkeypatch.setattr(share, "cloudflared_executable", lambda _: Path("fake.exe"))
    monkeypatch.setattr("uvicorn.Server", Server)
    monkeypatch.setattr(share, "QuickTunnel", lambda *_: tunnel)
    assert share.run_shared(FastAPI()) == code
    assert stopped.is_set()
    tunnel.stop.assert_called_once()
    assert servers[0].config.host == "127.0.0.1"
    assert servers[0].config.forwarded_allow_ips == "127.0.0.1"


def test_occupied_port_does_not_open_tunnel(monkeypatch):
    tunnel = Mock()
    monkeypatch.setattr(share, "cloudflared_executable", lambda _: Path("fake.exe"))
    monkeypatch.setattr(share, "QuickTunnel", tunnel)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert share.run_shared(FastAPI(), listener.getsockname()[1]) == 1
    tunnel.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--share", "--desktop"],
        ["--share", "--host", "0.0.0.0"],
        ["--port", "0"],
        ["--cloudflared-path", "file.exe"],
    ],
)
def test_invalid_share_cli_options_fail_before_starting(args):
    with pytest.raises(SystemExit) as error:
        exam.main(args)
    assert error.value.code == 2
