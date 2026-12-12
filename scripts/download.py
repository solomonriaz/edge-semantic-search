"""Fetch the BEIR copy of SciFact (Wadden et al., 2020) into data/."""

import io
import pathlib
import urllib.request
import zipfile

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    if (OUT / "scifact" / "corpus.jsonl").exists():
        print("already have data/scifact")
        return
    OUT.mkdir(exist_ok=True)
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(OUT)
    print(f"saved {OUT / 'scifact'}")


if __name__ == "__main__":
    main()
