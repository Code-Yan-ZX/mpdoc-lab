"""Incremental CPU-only validation of completed T029 physical wire artifacts.

The cache stores independently decoded evidence, never model responses for
generation. Final verification still hashes every compressed wire and metadata
file; cached decoding is accepted only for the same decoder and exact end row.
"""
from __future__ import annotations

import argparse
import base64
import copy
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
from io import BytesIO
import json
from pathlib import Path
import time

from src.t029 import runner as r


def file_sha(path):
    import hashlib
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def wire(spec):
    compressed = Path(spec["path"]).read_bytes()
    r.require(r.sha(compressed) == spec["stored_sha256"], "Compressed wire changed: " + spec["path"])
    body = gzip.decompress(compressed)
    r.require(r.sha(body) == spec["sha256"], "Raw wire changed: " + spec["path"])
    return body


def decode(start, end, decoder_sha):
    from PIL import Image
    rid = end["request_id"]
    r.require(end.get("outcome") == "response_received", "No determinate response for " + rid)
    r.require(start["request_wire"] == end["request_wire"], "Start/end request mismatch: " + rid)
    request_body = wire(end["request_wire"])
    request = json.loads(request_body)
    response_body = wire(end["response_wire"])
    try:
        response = json.loads(response_body)
    except ValueError:
        response = {}
    r.require(r.sha(r.encoded(request)) == end["request_sha256"], "Full canonical body hash mismatch: " + rid)
    r.require(r.sha(request_body) == end["request_sha256"], "Actual request byte hash mismatch: " + rid)
    r.require(response.get("choices") == end.get("choices") and response.get("usage") == end.get("usage"),
              "Raw response choices/usage differs: " + rid)
    images = []
    messages_without_image_data = copy.deepcopy(request["messages"])
    for message in messages_without_image_data:
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part.get("type") != "image_url":
                continue
            url = part["image_url"]["url"]
            r.require(url.startswith("data:image/png;base64,"), "Non-PNG image in wire: " + rid)
            image_bytes = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
            with Image.open(BytesIO(image_bytes)) as image:
                r.require(image.format == "PNG" and image.mode == "RGB", "Wire image is not RGB PNG: " + rid)
                r.require(not image.info.get("icc_profile") and image.info.get("transparency") is None,
                          "Canonical wire contains unaccounted color/alpha: " + rid)
                images.append(dict(png_sha256=r.sha(image_bytes), png_bytes=len(image_bytes), width=image.width,
                                   height=image.height, decoded_rgb_sha256=r.sha(image.tobytes())))
            part["image_url"]["url"] = "sha256:" + images[-1]["png_sha256"]
    r.require([dict(sha256=image["png_sha256"], bytes=image["png_bytes"]) for image in images] == end["images"],
              "Actual PNG identities differ from journal: " + rid)
    r.require(len(images) == end["image_count"], "Image count differs: " + rid)
    return dict(version="T029_decoded_wire_v2", request_id=rid, decoder_sha256=decoder_sha,
                end_event_sha256=r.sha(r.encoded(end)), request_wire=end["request_wire"], response_wire=end["response_wire"],
                actual_url=start["url"], actual_request_sha256=end["request_sha256"],
                sampling_payload={key: value for key, value in request.items() if key != "messages"},
                actual_messages_sha256=r.sha(r.encoded(request["messages"])), images=images,
                messages_without_image_data=messages_without_image_data,
                choices_sha256=r.sha(r.encoded(response.get("choices"))), usage=response.get("usage"),
                source_stage=end["stage"], source_sample_id=end["sample_id"], source_replica=end["replica"],
                source_gpu_id=end["gpu_id"], source_endpoint=end["endpoint"],
                no_API_calls=True)


def build(output=r.OUT, *, verify_all=False, workers=4, max_new=None, rebuild=False):
    output = Path(output)
    plan = json.loads((output / "plan.json").read_text())
    plan_hash = file_sha(output / "plan.json")
    decoder_sha = file_sha(__file__)
    cache_root = r.resolve(plan["config"]["artifact_dir"]) / ("audit_wire_cache_" + decoder_sha[:12])
    cache_root.mkdir(parents=True, exist_ok=True)
    index_path = output / "wire_audit_cache_index.json"
    started = time.monotonic()
    with (output / ".wire_audit_cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = r.rows(output / "physical_requests.jsonl")
        starts = {row["request_id"]: row for row in rows if row["event"] == "start"}
        ends = {row["request_id"]: row for row in rows if row["event"] == "end"}
        r.require(len(starts) == sum(row["event"] == "start" for row in rows), "Duplicate physical starts")
        r.require(len(ends) == sum(row["event"] == "end" for row in rows), "Duplicate physical ends")
        r.require(ends.keys() <= starts.keys(), "Physical completion without start")
        if index_path.exists():
            index = json.loads(index_path.read_text())
            r.require(index["plan_sha256"] == plan_hash, "Wire audit cache uses another plan")
            if index["decoder_sha256"] != decoder_sha:
                r.require(rebuild, "Wire audit cache uses another decoder; explicit rebuild required")
                r.save(output / ("wire_audit_cache_index_superseded_" + index["decoder_sha256"][:12] + ".json"), index)
                index = dict(version="T029_wire_audit_cache_index_v2", plan_sha256=plan_hash,
                             decoder_sha256=decoder_sha, entries={})
        else:
            index = dict(version="T029_wire_audit_cache_index_v2", plan_sha256=plan_hash,
                         decoder_sha256=decoder_sha, entries={})
        entries = index["entries"]
        r.require(entries.keys() <= ends.keys(), "Physical end ledger lost an already audited request")
        for rid, entry in entries.items():
            r.require(entry["end_event_sha256"] == r.sha(r.encoded(ends[rid])), "Audited physical completion row changed: " + rid)
        new = [(rid, end) for rid, end in ends.items() if rid not in entries and end.get("outcome") == "response_received"]
        if max_new is not None:
            new = new[:max_new]

        def inspect(item):
            rid, end = item
            metadata = decode(starts[rid], end, decoder_sha)
            path = cache_root / (rid + ".json")
            r.save(path, metadata)
            return rid, dict(path=str(path), sha256=file_sha(path), end_event_sha256=metadata["end_event_sha256"])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rid, entry in pool.map(inspect, new):
                entries[rid] = entry
        verified = 0
        if verify_all:
            def verify(item):
                rid, entry = item
                r.require(file_sha(entry["path"]) == entry["sha256"], "Wire audit metadata changed: " + rid)
                end = ends[rid]
                for kind in ("request_wire", "response_wire"):
                    r.require(file_sha(end[kind]["path"]) == end[kind]["stored_sha256"], "Previously audited compressed wire changed: " + rid)
                return 1
            with ThreadPoolExecutor(max_workers=workers) as pool:
                verified = sum(pool.map(verify, entries.items()))
        index.update(updated_unix=time.time(), physical_completed=len(ends), cached_requests=len(entries))
        r.save(index_path, index)
        result = dict(plan_sha256=plan_hash, decoder_sha256=decoder_sha, completed_physical=len(ends),
                      in_flight=len(starts) - len(ends), unknown_outcomes=[rid for rid, end in ends.items() if end.get("outcome") != "response_received"],
                      cached_requests=len(entries), newly_decoded_requests=len(new), final_compressed_rehashes=verified * 2,
                      cache_index_sha256=file_sha(index_path), elapsed_seconds=time.monotonic() - started,
                      no_API_calls=True)
        r.save(output / "wire_audit_cache_progress.json", result)
        return index, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=r.OUT)
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--rebuild-cache", action="store_true", help="Archive metadata index and decode again after an auditor-only decoder change")
    args = parser.parse_args()
    _, result = build(args.output, verify_all=args.verify_all, workers=args.workers, max_new=args.max_new,
                      rebuild=args.rebuild_cache)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
