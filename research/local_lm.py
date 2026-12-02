"""Guarded local GPU task model. NOT used by default: this machine hard-resets under GPU load."""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from harness import GPU_LOCK, STATS, cget, cput, h


class LocalLM:
    # GPU is shared with another agent: keep our footprint small, fixed and checked.
    CAP_GB = 3.6  # hard allocator cap for this process (weights ~3.1 GB fp16 + small KV cache)
    MARGIN_GB = 1.0  # free VRAM that must remain for others when we start
    MIN_FREE_GB = 0.4  # pause generation if the card's free VRAM drops below this
    BATCH = 8
    MAX_LEN = 1536

    def __init__(self, name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.name = name
        waited = 0
        while self._smi()[1] > self.OTHERS_MAX_GB:  # nothing of ours loaded yet: all usage is others'
            if waited == 0:
                print(f"GPU governor: another GPU job is running ({self._smi()[1]:.1f} GB used); waiting", flush=True)
            time.sleep(30)
            waited += 30
            if waited > self.MAX_PAUSE_S:
                raise SystemExit("GPU stayed busy; not starting")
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

    # Governor: never add load on top of another GPU job, a hot card, or a nearly full card.
    OTHERS_MAX_GB = 1.5  # VRAM used by other processes (desktop ~0.7 GB) above which we yield entirely
    MAX_TEMP_C = 78
    MAX_PAUSE_S = 4 * 3600

    @staticmethod
    def _smi():
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        t, used, pw = (float(x) for x in out.strip().split(","))
        return t, used / 1024, pw

    def _wait_for_headroom(self):
        waited, last_msg = 0.0, ""
        while True:
            temp, used_gb, power = self._smi()
            ours_gb = torch.cuda.memory_reserved() / 2**30 + 0.45  # + CUDA context
            others_gb = used_gb - ours_gb
            free_gb = torch.cuda.mem_get_info()[0] / 2**30
            reason = ""
            if others_gb > self.OTHERS_MAX_GB:
                reason = f"another GPU job is using ~{others_gb:.1f} GB"
            elif temp >= self.MAX_TEMP_C:
                reason = f"GPU at {temp:.0f}C"
            elif free_gb < self.MIN_FREE_GB:
                reason = f"only {free_gb:.2f} GB VRAM free"
            if not reason:
                if waited:
                    print(f"GPU governor: resuming after {waited:.0f}s pause", flush=True)
                return
            if reason.split(" ")[0] != last_msg:
                print(f"GPU governor: pausing ({reason}; {power:.0f} W)", flush=True)
                last_msg = reason.split(" ")[0]
            torch.cuda.empty_cache()
            time.sleep(15)
            waited += 15
            if waited > self.MAX_PAUSE_S:
                raise RuntimeError(f"GPU unavailable for {self.MAX_PAUSE_S}s ({reason}); aborting")

    def _generate(self, texts, max_new_tokens):
        bs = len(texts)
        ooms = 0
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
                ooms += 1
                bs = max(1, bs // 2)
                backoff = min(300, 15 * 2**ooms)  # never spin on a full card
                print(f"OOM; backing off {backoff}s, retrying with batch {bs}", flush=True)
                time.sleep(backoff)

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
