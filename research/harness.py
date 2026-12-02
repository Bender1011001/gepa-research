"""Benchmark harness: run GEPA on hidden-rule tasks, report held-out test score of the returned best candidate.

Usage: python research/harness.py --tag baseline [--tasks triage,ledger] [--seeds 0,1,2,3,4] [--budget 300]
Task LM: local Qwen2.5-1.5B-Instruct (greedy, disk-cached). Reflection LM: DeepSeek deepseek-chat (disk-cached).
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import gepa
from gepa.core.adapter import EvaluationBatch
from tasks import TASKS, make_splits

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sqlite3.connect(os.path.join(HERE, "cache.sqlite"), check_same_thread=False)
CACHE.execute("create table if not exists c (k text primary key, v text)")
LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
STATS = {"refl_calls": 0, "refl_in": 0, "refl_out": 0, "task_gen": 0}


def cget(k):
    with LOCK:
        r = CACHE.execute("select v from c where k=?", (k,)).fetchone()
    return r[0] if r else None


def cput(k, v):
    with LOCK:
        CACHE.execute("insert or replace into c values (?,?)", (k, v))
        CACHE.commit()


def h(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class LocalLM:
    # GPU is shared with another agent: keep our footprint small, fixed and checked.
    CAP_GB = 3.6  # hard allocator cap for this process (weights ~3.1 GB fp16 + small KV cache)
    MARGIN_GB = 1.0  # free VRAM that must remain for others when we start
    MIN_FREE_GB = 0.4  # pause generation if the card's free VRAM drops below this
    BATCH = 8
    MAX_LEN = 1536

    def __init__(self, name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.name = name
        free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
        need = self.CAP_GB + self.MARGIN_GB
        if free < need:
            raise SystemExit(f"Refusing to start: {free:.1f} GB VRAM free, need {need:.1f} GB (cap + margin).")
        torch.cuda.set_per_process_memory_fraction(self.CAP_GB / total)
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
        print(f"LocalLM loaded; allocator cap {self.CAP_GB} GB of {total:.1f} GB; "
              f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)

    def __call__(self, systems, users, max_new_tokens=64):
        with GPU_LOCK:
            return self._call(systems, users, max_new_tokens)

    def _wait_for_headroom(self):
        for _ in range(120):  # up to ~10 min
            free = torch.cuda.mem_get_info()[0] / 2**30
            if free >= self.MIN_FREE_GB:
                return
            print(f"VRAM low ({free:.2f} GB free); pausing generation", flush=True)
            torch.cuda.empty_cache()
            time.sleep(5)
        raise RuntimeError("VRAM stayed exhausted for 10 minutes; aborting")

    def _generate(self, texts, max_new_tokens):
        bs = len(texts)
        while True:
            try:
                res = []
                for s in range(0, len(texts), bs):
                    self._wait_for_headroom()
                    enc = self.tok(texts[s : s + bs], return_tensors="pt", padding=True, truncation=True,
                                   max_length=self.MAX_LEN).to("cuda")
                    with torch.no_grad():
                        gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                                  pad_token_id=self.tok.eos_token_id)
                    n = enc["input_ids"].shape[1]
                    res += [self.tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]
                    del enc, gen
                return res
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    time.sleep(10)
                bs = max(1, bs // 2)
                print(f"OOM inside cap; retrying with batch {bs}", flush=True)

    def _call(self, systems, users, max_new_tokens):
        keys = [h("task", self.name, s, u) for s, u in zip(systems, users)]
        outs = [cget(k) for k in keys]
        todo = [i for i, o in enumerate(outs) if o is None]
        for start in range(0, len(todo), self.BATCH):
            idx = todo[start : start + self.BATCH]
            texts = [
                self.tok.apply_chat_template(
                    [{"role": "system", "content": systems[i]}, {"role": "user", "content": users[i]}],
                    tokenize=False, add_generation_prompt=True)
                for i in idx
            ]
            gen_texts = self._generate(texts, max_new_tokens)
            for j, i in enumerate(idx):
                o = gen_texts[j]
                outs[i] = o
                cput(keys[i], o)
                STATS["task_gen"] += 1
        return outs


def make_reflection_lm(run_seed):
    def lm(prompt):
        if not isinstance(prompt, str):
            prompt = json.dumps(prompt)
        k = h("refl", str(run_seed), prompt)
        v = cget(k)
        if v is not None:
            return v
        for attempt in range(6):
            try:
                r = requests.post("https://api.deepseek.com/chat/completions",
                                  headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
                                  json={"model": "deepseek-chat", "messages": [{"role": "user", "content": prompt}],
                                        "temperature": 1.0, "max_tokens": 4000}, timeout=180)
                j = r.json()
                v = j["choices"][0]["message"]["content"]
                STATS["refl_calls"] += 1
                STATS["refl_in"] += j["usage"]["prompt_tokens"]
                STATS["refl_out"] += j["usage"]["completion_tokens"]
                break
            except Exception as e:  # noqa: BLE001
                print("reflection retry", attempt, e, file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("reflection failed")
        cput(k, v)
        return v
    return lm


class NullLogger:
    def log(self, *a, **k):
        pass


class TaskAdapter:
    propose_new_texts = None

    def __init__(self, lm, task):
        self.lm, self.task = lm, task
        self.score_fn = TASKS[task]["score"]

    def evaluate(self, batch, candidate, capture_traces=False):
        instr = candidate["instructions"]
        outs = self.lm([instr] * len(batch), [d["input"] for d in batch])
        scores, trajs = [], []
        for d, o in zip(batch, outs):
            s, fb = self.score_fn(o, d["answer"])
            scores.append(s)
            trajs.append({"input": d["input"], "output": o, "feedback": fb})
        return EvaluationBatch(outputs=outs, scores=scores, trajectories=trajs if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = [{"Inputs": t["input"], "Generated Outputs": t["output"], "Feedback": t["feedback"]}
                for t in eval_batch.trajectories]
        return {c: recs for c in components_to_update}


def run_one(lm, task, seed, budget):
    train, val, test = make_splits(task)
    adapter = TaskAdapter(lm, task)
    res = gepa.optimize(
        seed_candidate={"instructions": TASKS[task]["seed"]},
        trainset=train, valset=val, adapter=adapter,
        reflection_lm=make_reflection_lm(seed),
        max_metric_calls=budget, seed=seed, display_progress_bar=False,
        raise_on_exception=False, logger=NullLogger(),
    )
    best = res.best_candidate
    test_scores = adapter.evaluate(test, best).scores
    seed_test = adapter.evaluate(test, {"instructions": TASKS[task]["seed"]}).scores
    return {
        "task": task, "seed": seed, "test": sum(test_scores) / len(test_scores),
        "seed_test": sum(seed_test) / len(seed_test), "val": res.val_aggregate_scores[res.best_idx],
        "n_cand": len(res.candidates), "best_prompt": best["instructions"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tasks", default="triage,ledger")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    run_dir = os.path.join(HERE, "results", a.tag)
    os.makedirs(run_dir, exist_ok=True)
    lm = LocalLM()
    results = []
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    jobs = [(task, int(s)) for task in a.tasks.split(",") for s in a.seeds.split(",")]
    todo = []
    for task, s in jobs:
        p = os.path.join(run_dir, f"{task}_{s}.json")
        if os.path.exists(p):
            results.append(json.load(open(p)))
        else:
            todo.append((task, s))
    print(f"[{a.tag}] {len(results)} runs already done, {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(max(1, min(len(todo), a.workers))) as ex:
        futs = {ex.submit(run_one, lm, task, s, a.budget): (task, s) for task, s in todo}
        for fu in as_completed(futs):
            task, s = futs[fu]
            r = fu.result()
            results.append(r)
            json.dump(r, open(os.path.join(run_dir, f"{task}_{s}.json"), "w"), indent=1)
            print(f"[{a.tag}] {task} seed={s} test={r['test']:.3f} val={r['val']:.3f} cands={r['n_cand']} "
                  f"seed_test={r['seed_test']:.3f} t={time.time()-t0:.0f}s "
                  f"vram_peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
    by_task = {}
    for r in results:
        by_task.setdefault(r["task"], []).append(r["test"])
    summary = {t: sum(v) / len(v) for t, v in by_task.items()}
    summary["mean"] = sum(summary.values()) / len(by_task)
    cost = STATS["refl_in"] * 0.28e-6 + STATS["refl_out"] * 0.42e-6
    print(f"[{a.tag}] SUMMARY {json.dumps({k: round(v, 4) for k, v in summary.items()})} stats={STATS} "
          f"cost~${cost:.3f}", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{a.tag}.json"), "w") as f:
        json.dump({"summary": summary, "runs": results, "stats": STATS, "args": vars(a)}, f, indent=1)


if __name__ == "__main__":
    main()
