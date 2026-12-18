import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from constrained_decode import Grammar, State
from weights import MODEL
from prompt import Prompt, CFG
from fallback import restore


class Engine:
    def __init__(self, backend):
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL,
                dtype=torch.float16,
                attn_implementation=backend,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        self.g = Grammar(self.tok)
        self.prompt = Prompt(self.tok)
        self.oom = 0
        for n in (1, 5, 10, 11, 79, 476):
            state = State(self.g, n)
            tokens = []
            for j in range(min(n, 10)):
                for t in self.g.tokens(f"c{n-j:03}", j > 0):
                    assert t in state.allowed()
                    tokens.append(t)
                    done = state.step(t)
            assert done and len(tokens) <= CFG["output"]
            assert (
                restore(self.tok.decode(tokens), list(range(n)), list(range(n)))[0][
                    : min(n, 10)
                ]
                == list(reversed(range(n)))[:10]
            )
        print("model loaded, C4 trie passed", backend, flush=True)

    @torch.inference_mode()
    def decode(self, ids, n, constrained, start, limit, rec):
        x = torch.tensor([ids], device="cuda")
        kv = None
        state = State(self.g, n) if constrained else None
        for _ in range(CFG["output"]):
            if time.perf_counter() - start >= limit:
                return "timeout"
            out = self.model(
                **(
                    self.prefill(x)
                    if kv is None and hasattr(self, "prefill")
                    else {"input_ids": x}
                ),
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            kv = out.past_key_values
            logits = out.logits[0, -1]
            allowed = state.allowed() if state else None
            scores = logits[allowed] if state else logits
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("nonfinite logits")
            j = scores.argmax().item()
            token = allowed[j] if state else j
            if not rec["tokens"]:
                rec["ttft_ms"] = (time.perf_counter() - start) * 1000
            if token == self.tok.eos_token_id:
                break
            rec["tokens"].append(token)
            if state and state.step(token):
                break
            x = torch.tensor([[token]], device="cuda")
        return "timeout" if time.perf_counter() - start >= limit else ""

    def run(self, page, notes, mode, limit):
        start = time.perf_counter()
        n = len(page["pid"])
        display = (
            np.random.default_rng([CFG["seed"], page["qid"], int(mode == "permute")])
            .permutation(n)
            .tolist()
        )
        rec = dict(
            qid=page["qid"],
            display=display,
            tokens=[],
            ttft_ms=None,
            input_tokens=0,
            compression=[],
            decode_ms=0,
        )
        reason = ""
        if n > 1:
            ids, rec["compression"] = self.prompt.build(
                page, display, notes, mode != "no_rank"
            )
            rec["input_tokens"] = len(ids) or rec["compression"][-1]
            if not ids:
                reason = "budget"
            else:
                before = time.perf_counter()
                try:
                    reason = self.decode(ids, n, mode != "free", start, limit, rec)
                    self.oom = 0
                except torch.cuda.OutOfMemoryError:
                    self.oom += 1
                    if self.oom >= 5:
                        raise
                    reason = "oom"
                if reason == "oom":
                    torch.cuda.empty_cache()
                rec["decode_ms"] = (time.perf_counter() - before) * 1000
        raw = self.tok.decode(rec["tokens"])
        order, route = restore(raw, display, page["up"], reason)
        rec.update(
            raw=raw,
            order=order,
            route=route,
            latency_ms=(time.perf_counter() - start) * 1000,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        return rec
