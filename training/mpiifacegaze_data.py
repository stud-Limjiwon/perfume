"""MPIIFaceGaze의 참가자 균형 표본을 공식 ZIP에서 부분 읽기로 가져온다."""

import argparse
import binascii
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import struct
from threading import local
import time
import zipfile
import zlib

import httpx
import numpy as np

from config.settings import PROJECT_ROOT
from training.download_mpiifacegaze import API, DOI

FILE_ID = 198951
ARCHIVE_SIZE = 957192215
ARCHIVE_MD5 = "dcd051b577c55701e143957edac8be51"


@dataclass(frozen=True)
class Sample:
    subject: str
    image: str
    landmarks: tuple
    rotation: tuple
    raw: tuple

    def as_dict(self):
        return dict(
            subject=self.subject,
            image=self.image,
            landmarks=self.landmarks,
            rotation=self.rotation,
            raw=self.raw,
        )


def parse_annotations(text, subject):
    samples = []
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 28:
            raise ValueError(f"{subject}: 28열 주석이 아닙니다 ({len(fields)})")
        relative = PurePosixPath(fields[0])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("허용하지 않는 영상 경로")
        numbers = np.asarray(fields[1:27], dtype=float)
        if not np.isfinite(numbers).all():
            raise ValueError("유한하지 않은 주석")
        image = f"Data/{subject}/{relative.as_posix()}"
        if image in seen:
            continue
        seen.add(image)
        points = tuple(tuple(numbers[i : i + 2]) for i in range(2, 14, 2))
        samples.append(
            Sample(subject, image, points, tuple(numbers[14:17]), tuple(fields))
        )
    return samples


def balanced_sample(samples, per_person=100, seed=42):
    selected = []
    for subject in sorted({s.subject for s in samples}):
        pool = sorted(
            (s for s in samples if s.subject == subject), key=lambda s: s.image
        )
        rng = random.Random(f"{seed}:{subject}")
        selected.extend(rng.sample(pool, min(per_person, len(pool))))
    return sorted(selected, key=lambda s: (s.subject, s.image))


class RangeFile:
    def __init__(self, client, url, size):
        self.client = client
        self.url = url
        self.size = size
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = (
            offset
            if whence == 0
            else self.pos + offset
            if whence == 1
            else self.size + offset
        )
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, size=-1):
        size = min(size if size >= 0 else self.size - self.pos, self.size - self.pos)
        if size <= 0:
            return b""
        if size > 16 * 1024 * 1024:
            raise ValueError("예상 범위를 넘는 ZIP 메타데이터 읽기")
        result = range_bytes(self.client, self.url, self.pos, self.pos + size - 1)
        self.pos += len(result)
        return result


def range_bytes(client, url, start, end):
    for attempt in range(3):
        try:
            with client.stream(
                "GET", url, headers={"Range": f"bytes={start}-{end}"}
            ) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get(
                    "content-range", ""
                ).startswith(f"bytes {start}-"):
                    raise ValueError("부분 읽기 응답이 아닙니다.")
                result = response.read()
                if len(result) != end - start + 1:
                    raise ValueError("부분 파일 길이 불일치")
                return result
        except (httpx.HTTPError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def decode_member(info, data):
    if data[:4] != b"PK\x03\x04":
        raise ValueError("ZIP 로컬 헤더 불일치")
    fields = struct.unpack("<4s5H3I2H", data[:30])
    offset = 30 + fields[-2] + fields[-1]
    compressed = data[offset : offset + info["compressed"]]
    if len(compressed) != info["compressed"]:
        raise ValueError("ZIP 멤버 범위 부족")
    if info["compression"] == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(compressed, -15)
    elif info["compression"] == zipfile.ZIP_STORED:
        content = compressed
    else:
        raise ValueError("지원하지 않는 ZIP 압축 방식")
    if (
        len(content) != info["size"]
        or binascii.crc32(content) & 0xFFFFFFFF != info["crc"]
    ):
        raise ValueError("ZIP CRC 검증 실패")
    return content


def prepare(destination, per_person=100, seed=42, workers=4):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    index_path = destination / "archive-index.json"
    with httpx.Client(timeout=45, trust_env=False, follow_redirects=True) as client:
        # Redirect URL is used only in memory; expiring S3 signatures are never published.
        with client.stream(
            "GET", API + f"/access/datafile/{FILE_ID}", headers={"Range": "bytes=0-0"}
        ) as response:
            response.raise_for_status()
            assert response.status_code == 206
            url = str(response.url)
            response.read()
        if index_path.exists():
            cached = json.loads(index_path.read_text(encoding="utf-8"))
            assert cached["archive_md5"] == ARCHIVE_MD5
            index = cached["files"]
        else:
            print("ZIP 파일 목록을 읽고 있습니다...", flush=True)
            with zipfile.ZipFile(RangeFile(client, url, ARCHIVE_SIZE)) as archive:
                index = {
                    i.filename: dict(
                        offset=i.header_offset,
                        compressed=i.compress_size,
                        size=i.file_size,
                        crc=i.CRC,
                        compression=i.compress_type,
                        extra=len(i.extra),
                    )
                    for i in archive.infolist()
                    if i.filename.startswith("Data/") and not i.is_dir()
                }
            index_path.write_text(
                json.dumps({"archive_md5": ARCHIVE_MD5, "files": index}),
                encoding="utf-8",
            )
        print(f"공식 ZIP 목록 {len(index)}개", flush=True)
    output = (destination / f"subset-{per_person}-seed{seed}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    thread = local()
    clients = []

    def extract(name):
        relative = PurePosixPath(name)
        target = (output / relative.as_posix()).resolve()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not target.is_relative_to(output)
        ):
            raise ValueError(f"허용하지 않는 ZIP 경로: {name!r} / {target} / {output}")
        info = index[name]
        if target.exists():
            content = target.read_bytes()
            if (
                len(content) != info["size"]
                or binascii.crc32(content) & 0xFFFFFFFF != info["crc"]
            ):
                raise ValueError(f"기존 파일 불일치: {name}")
        else:
            if not hasattr(thread, "client"):
                thread.client = httpx.Client(timeout=45, trust_env=False)
                clients.append(thread.client)
            start = info["offset"]
            end = min(
                ARCHIVE_SIZE - 1,
                start
                + 30
                + len(name.encode())
                + info["extra"]
                + info["compressed"]
                + 1024,
            )
            data = range_bytes(thread.client, url, start, end)
            content = decode_member(info, data)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                file.write(content)
        return name, hashlib.sha256(content).hexdigest()

    checksums = {}
    try:
        annotations = [f"Data/p{i:02d}/p{i:02d}.txt" for i in range(15)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, sha in pool.map(extract, annotations):
                checksums[name] = sha
        samples = []
        raw_count = 0
        for name in annotations:
            text = (output / name).read_text(encoding="utf-8-sig")
            raw_count += len(text.splitlines())
            samples.extend(parse_annotations(text, PurePosixPath(name).parts[1]))
        selected = balanced_sample(samples, per_person, seed)
        print(
            f"중복 제거 후 {len(samples)}개에서 {len(selected)}개 선택 (참가자 {len(set(s.subject for s in selected))}명)",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(extract, s.image): s.image for s in selected}
            for n, future in enumerate(as_completed(pending), 1):
                name, sha = future.result()
                checksums[name] = sha
                if n % 100 == 0 or n == len(selected):
                    print(f"표본 준비 {n}/{len(selected)}", flush=True)
    finally:
        for client in clients:
            client.close()
    manifest = dict(
        schema=1,
        dataset="MPIIFaceGaze",
        doi=DOI,
        license="CC BY-NC-SA 4.0",
        source_api=API + f"/access/datafile/{FILE_ID}",
        source_file_size=ARCHIVE_SIZE,
        source_file_md5=ARCHIVE_MD5,
        whole_archive_md5_verified=False,
        integrity="selected members verified against ZIP CRC32; SHA256 per selected member",
        download_mode="official HTTP ranges, no full archive extraction",
        seed=seed,
        per_person=per_person,
        annotation_rows=raw_count,
        unique_images=len(samples),
        created_utc=datetime.now(timezone.utc).isoformat(),
        samples=[s.as_dict() for s in selected],
        sha256=checksums,
    )
    path = output / "manifest.json"
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"MANIFEST {path.resolve()}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path, default=PROJECT_ROOT / "data/raw/MPIIFaceGaze"
    )
    parser.add_argument("--per-person", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.per_person <= 0 or not 1 <= args.workers <= 8:
        parser.error("표본 수는 양수, workers는 1~8이어야 합니다.")
    prepare(args.destination, args.per_person, args.seed, args.workers)


if __name__ == "__main__":
    main()
