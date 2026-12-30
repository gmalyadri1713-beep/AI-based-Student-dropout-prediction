"""Download the UCI dataset (id 697, CC BY 4.0) to datasets/uci_student_dropout.csv.

    python datasets/download_uci.py
"""
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
URLS = [
    "https://archive.ics.uci.edu/static/public/697/data.csv",
    "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip",
]
TARGET = os.path.join(ROOT, "datasets", "uci_student_dropout.csv")


def download(target=TARGET):
    from ml.preprocessing import DatasetError, detect_schema, read_table
    problems = []
    for url in URLS:
        partial = target + ".part"
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
            if body[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(body)) as archive:
                    name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
                    body = archive.read(name)
            with open(partial, "wb") as fh:
                fh.write(body)
            frame = read_table(partial)
            if detect_schema(frame) != "uci" or "target" not in frame.columns:
                raise DatasetError("unexpected columns")
            os.replace(partial, target)
            return len(frame)
        except Exception as exc:
            problems.append(f"{url}: {exc}")
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    raise RuntimeError("The UCI file could not be downloaded. " + " | ".join(problems))


if __name__ == "__main__":
    print(f"Saved {download()} rows to {TARGET}")
