"""Convert an arm jsonl to the standing evaluator input format."""
import json, sys
from pathlib import Path
ROOT = Path("research/results/T104")

def answer_of(r):
    p = r.get("parsed") or {}
    a = p.get("answer")
    if a is None or a == "":
        a = r.get("raw", "")
    return a

def main(src):
    rows = [json.loads(l) for l in open(ROOT / src)]
    out = []
    for r in rows:
        out.append({"doc_id": r["doc_id"], "question": r["question"],
                    "final_answer": answer_of(r), "evidence_pages": r.get("gold", [])})
    p = ROOT / (Path(src).stem + "_toeval.jsonl")
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n")
    print("wrote", len(out), p)

if __name__ == "__main__":
    main(sys.argv[1])
