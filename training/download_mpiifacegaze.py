"""공식 DaRUS의 MPIIFaceGaze 공개 배포본을 검증해 평가 전용 경로에 보관한다."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import httpx

from config.settings import PROJECT_ROOT

DOI = "doi:10.18419/DARUS-3240"
API = "https://darus.uni-stuttgart.de/api"


def checksum(path, algorithm="md5"):
    digest = hashlib.new(algorithm)
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def download(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        timeout=httpx.Timeout(45, connect=15), trust_env=False, follow_redirects=True
    ) as client:
        response = client.get(
            API + "/datasets/:persistentId/", params={"persistentId": DOI}
        )
        response.raise_for_status()
        metadata = response.json()["data"]["latestVersion"]
        entries = {entry["dataFile"]["filename"]: entry for entry in metadata["files"]}
        entry = entries["Data.zip"]
        info = entry["dataFile"]
        if (
            entry.get("restricted")
            or metadata.get("license", {}).get("name") != "CC BY-NC-SA 4.0"
        ):
            raise RuntimeError("공개 배포/라이선스 정보를 확인하세요.")
        if info["checksum"]["type"] != "MD5":
            raise RuntimeError("지원하지 않는 체크섬 형식입니다.")
        expected = info["checksum"]["value"]
        path = destination / "Data.zip"
        for name in ("readme.txt", "changelog.txt"):
            target = destination / name
            if not target.exists():
                response = client.get(
                    API + "/access/datafile/" + str(entries[name]["dataFile"]["id"])
                )
                response.raise_for_status()
                with target.open("xb") as file:
                    file.write(response.content)
        if path.exists():
            if path.stat().st_size != info["filesize"] or checksum(path) != expected:
                raise RuntimeError(
                    "기존 Data.zip이 공식 체크섬과 다릅니다. 덮어쓰지 않습니다."
                )
            print("기존 데이터 체크섬: 통과", flush=True)
        else:
            partial = destination / "Data.zip.part"
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            started = time.monotonic()
            last = 0
            with client.stream(
                "GET", API + "/access/datafile/" + str(info["id"]), headers=headers
            ) as response:
                response.raise_for_status()
                if offset and (
                    response.status_code != 206
                    or not response.headers.get("content-range", "").startswith(
                        f"bytes {offset}-"
                    )
                ):
                    raise RuntimeError(
                        "안전한 이어받기를 지원하지 않는 응답입니다. 기존 부분 파일을 유지합니다."
                    )
                with partial.open("ab" if offset else "xb") as file:
                    size = offset
                    for block in response.iter_bytes(1024 * 1024):
                        file.write(block)
                        size += len(block)
                        if size > info["filesize"]:
                            raise RuntimeError("공식 크기를 초과했습니다.")
                        if time.monotonic() - last > 5:
                            print(
                                f"다운로드 {size / 1e6:.1f}/{info['filesize'] / 1e6:.1f} MB",
                                flush=True,
                            )
                            last = time.monotonic()
            if (
                partial.stat().st_size != info["filesize"]
                or checksum(partial) != expected
            ):
                raise RuntimeError("데이터 무결성 검증에 실패했습니다.")
            partial.rename(path)
            print(
                f"데이터 체크섬: 통과 / {time.monotonic() - started:.1f}초", flush=True
            )
        provenance = {
            "dataset": "MPIIFaceGaze",
            "persistent_id": DOI,
            "source": "https://darus.uni-stuttgart.de/dataset.xhtml?persistentId="
            + DOI,
            "license": metadata["license"],
            "file": info,
            "sha256": checksum(path, "sha256"),
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "non-commercial academic evaluation; no model training",
        }
        (destination / "source.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(str(path.resolve()), flush=True)
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path, default=PROJECT_ROOT / "data/raw/MPIIFaceGaze"
    )
    args = parser.parse_args()
    download(args.destination)


if __name__ == "__main__":
    main()
