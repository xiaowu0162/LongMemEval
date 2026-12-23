#!/usr/bin/env python3
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from openai import OpenAI

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src/evaluation")))
from evaluate_qa import get_anscheck_prompt

def main():
    hyp_file, ref_file = sys.argv[1], sys.argv[2]
    concurrency = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    result_file = hyp_file + ".eval-results-gpt-4o"
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url="https://openrouter.ai/api/v1")
    hypotheses = [json.loads(line) for line in open(hyp_file) if line.strip()]
    references = json.load(open(ref_file))
    qid2qdata = {entry["question_id"]: entry for entry in references}

    def judge_one(entry):
        qid = entry["question_id"]
        ref = qid2qdata[qid]
        prompt = get_anscheck_prompt(ref["question_type"], ref["question"], ref["answer"], entry["hypothesis"], abstention="_abs" in qid)
        for attempt in range(6):
            try:
                resp = client.chat.completions.create(model="openai/gpt-4o-2024-08-06", messages=[{"role": "user", "content": prompt}], n=1, temperature=0, max_tokens=10)
                txt = (resp.choices[0].message.content or "").strip()
                out = dict(entry)
                out["autoeval_label"] = {"model": "gpt-4o-2024-08-06", "label": "yes" in txt.lower(), "raw": txt}
                return out
            except Exception:
                if attempt == 5: raise
                time.sleep(min(20, 1.5 * (2 ** attempt)))

    results = {}
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for fut in as_completed([ex.submit(judge_one, h) for h in hypotheses if h["question_id"] in qid2qdata]):
            res = fut.result()
            results[res["question_id"]] = res

    ordered = [results[h["question_id"]] for h in hypotheses if h["question_id"] in results]
    with open(result_file, "w") as f:
        for r in ordered: f.write(json.dumps(r) + "\n")

    qtype2acc = {}
    ok = 0
    for r in ordered:
        lbl = 1 if r["autoeval_label"]["label"] else 0
        ok += lbl
        qtype2acc.setdefault(qid2qdata[r["question_id"]]["question_type"], []).append(lbl)
    print(f"JUDGE_DONE file={os.path.basename(result_file)} n={len(ordered)} overall={ok/len(ordered):.4f} ({ok}/{len(ordered)})")
    for qt, vals in sorted(qtype2acc.items()):
        print(f"  {qt}: {np.mean(vals):.4f} ({sum(vals)}/{len(vals)})")

if __name__ == "__main__":
    main()
