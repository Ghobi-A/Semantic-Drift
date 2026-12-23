"""Download only the frequency-table member of Stanford's 4.9 GB COHA ZIP."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = "https://snap.stanford.edu/historical_embeddings/coha-word.zip"
SIZE = 4_896_084_170
MEMBER = "coha-word/freqs.pkl"
SHA256 = "cf2d527b964ab87da206c7e8922ee7bd336b7ee9d238fdec6479d3ec7642cac9"


def download_range(start, end):
    request = Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise ValueError("The upstream archive or its byte-range support changed.")
        data = response.read()
    if len(data) != end - start + 1:
        raise ValueError("Incomplete upstream byte range")
    return data


def fetch():
    tail = SIZE - 65536
    with TemporaryFile() as scratch:
        scratch.seek(tail)
        scratch.write(download_range(tail, SIZE - 1))
        with ZipFile(scratch) as archive:
            member = archive.getinfo(MEMBER)
            offset = member.header_offset
            # Include local name, ZIP64 extra fields and the compressed contents.
            end = offset + member.compress_size + 196
            scratch.seek(offset)
            scratch.write(download_range(offset, end))
            data = archive.read(member)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Frequency table differs from the published experiment input")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("historical/inputs/freqs.pkl"))
    args = parser.parse_args()
    data = fetch()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)


if __name__ == "__main__":
    main()
