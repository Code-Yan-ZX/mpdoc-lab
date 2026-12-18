"""Download projected PubTables-v2 PDFs from PMC OA for a fresh cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import urllib.request


def fetch(ident, output):
    path = output / f"{ident}.pdf"
    if path.exists() and path.stat().st_size > 1000:
        return ident, "exists"
    url = f"https://pmc-oa-opendata.s3.amazonaws.com/{ident}.1/{ident}.1.pdf"
    for _ in range(2):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                data = response.read()
            if data.startswith(b"%PDF-"):
                path.write_bytes(data)
                return ident, "ok"
            return ident, "not_pdf"
        except Exception as error:
            last = str(error)[:100]
    return ident, f"failed:{last}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ids", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = json.loads(args.ids.read_text(encoding="utf-8"))
    ids = [record["id"] if isinstance(record, dict) else record for record in records]
    counts = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, ident, args.out) for ident in ids]
        for future in as_completed(futures):
            ident, status = future.result()
            counts[status] = counts.get(status, 0) + 1
            print(ident, status, flush=True)
    print(counts)


if __name__ == "__main__":
    main()