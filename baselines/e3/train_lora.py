import os, json, sys, time, math, shutil, gc, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from weights import MODEL, REV
from inference import Engine
from prompt import Prompt
from constrained_decode import Grammar
from prepare_inputs import ROOT, E1, prepare, score, sample
from sft_dataset import example, positions, Projector
import queue_g0 as g0
from queue_g0 import save, frozen, run_parts, stage

ROOTOUT = ROOT / "e3-sft/qwen25-3b-sft-v1"
G0 = ROOT / "e3-g0/qwen25-3b-v1"
VIS = ROOT / "e2-vision/search-qwen2vl-v1"
g0.OUT = ROOTOUT


def space():
    if shutil.disk_usage(ROOTOUT).free < 100 * 2**30:
        raise RuntimeError("free space below 100 GiB")


class Adapter(Engine):
    def __init__(self, kind, quant, backend, source):
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.g = Grammar(self.tok)
        self.prompt = Prompt(self.tok)
        self.oom = 0
        self.rate = 0
        kw = dict(
            local_files_only=True, dtype=torch.float16, attn_implementation=backend
        )
        if quant:
            kw.update(
                device_map={"": 0},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            )
        net = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
        if quant:
            net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=False)
        else:
            net = net.cuda()
        if kind == "g1":
            self.model = get_peft_model(
                net,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=[
                        x + "_proj" for x in ("q", "k", "v", "o", "gate", "up", "down")
                    ],
                    task_type="CAUSAL_LM",
                ),
            )
        else:
            self.model = PeftModel.from_pretrained(net, str(source), is_trainable=True)
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.model.config.use_cache = False
        self.project = None
        if kind in ("project", "gate"):
            info = pd.read_parquet(VIS / "note_index.parquet").set_index(
                "note_idx", verify_integrity=True
            )
            self.rows = info.row.to_dict()
            self.mask = np.load(VIS / "visual_mask.npy")
            self.v = np.load(VIS / "visual_features.npy", mmap_mode="r")
            assert self.v.shape == (len(info), 3584) and np.array_equal(
                self.mask, info.sort_values("row").valid
            )
            self.random = np.random.default_rng(2026).random(len(self.mask))
            self.project = Projector(net.config.hidden_size, kind == "gate").cuda()

    def run(self, page, notes, mode, limit):
        self.page = page
        return super().run(page, notes, mode, limit)

    def prefill(self, x):
        if self.project is None:
            return dict(input_ids=x)
        p = self.page
        order = np.random.default_rng([2026, p["qid"], 0]).permutation(len(p["pid"]))
        return self.inject(x, x[0].tolist(), [p["pid"][i] for i in order])

    def inject(self, x, ids, pids):
        if self.project is None:
            return dict(input_ids=x)
        pos = positions(self.tok, ids, len(pids))
        rows = np.array([self.rows[i] for i in pids])
        valid = torch.as_tensor(
            self.mask[rows] & (self.random[rows] >= self.rate), device="cuda"
        )
        emb = self.model.get_input_embeddings()(x)
        v = torch.tensor(self.v[rows], device="cuda")
        delta = self.project(emb[0, pos], v, valid)
        return dict(
            inputs_embeds=emb.index_add(
                1, torch.tensor(pos, device="cuda"), delta.to(emb.dtype)[None]
            )
        )

    def loss(self, item):
        ids, answer, pids = item
        x = torch.tensor([ids + answer[:-1]], device="cuda")
        # Only assistant tokens, including EOS, contribute to the loss.
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.model(
                **self.inject(x, ids, pids), use_cache=False, logits_to_keep=len(answer)
            ).logits
            return F.cross_entropy(
                logits[0].float(), torch.tensor(answer, device="cuda")
            )

    def params(self):
        params = [p for n, p in self.model.named_parameters() if p.requires_grad]
        assert params and all(
            "lora_" in n for n, p in self.model.named_parameters() if p.requires_grad
        )
        return params

    def dump(self, d):
        self.model.save_pretrained(str(d), save_embedding_layers=False)
        if self.project is not None:
            torch.save(self.project.state_dict(), d / "projector.pt")

    def load(self, d):
        from safetensors.torch import load_file

        set_peft_model_state_dict(
            self.model, load_file(str(d / "adapter_model.safetensors"))
        )
        if self.project is not None:
            self.project.load_state_dict(
                torch.load(d / "projector.pt", weights_only=True)
            )


def metric(df, rows):
    sub = df[df.qid.isin([r["qid"] for r in rows])]
    assert sub.qid.unique().tolist() == [r["qid"] for r in rows]
    return (
        score(sub, np.concatenate([-np.argsort(r["order"]) for r in rows]))
        .mean()
        .to_dict()
    )


def learn(eng, pages, notes, df, val, d, kind, limit, smoke):
    torch.manual_seed(2026)
    g2 = kind != "g1"
    epochs = 1 if smoke or g2 else 2
    params = eng.params()
    groups = [dict(params=params, lr=2e-5 if g2 else 1e-4)]
    if eng.project is not None:
        extra = list(eng.project.parameters())
        groups.append(dict(params=extra, lr=1e-4))
        params = params + extra
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = math.ceil(len(pages) / 16) * epochs
    sched = get_cosine_schedule_with_warmup(
        opt, 0 if smoke else int(0.03 * steps), steps
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=64.0)
    step = epoch0 = offset = 0
    history = []
    d.mkdir(exist_ok=True)
    ckpts = sorted(d.glob("step-*.pt"))

    def resume(path):
        c = torch.load(path, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(eng.model, c["lora"])
        if eng.project is not None:
            eng.project.load_state_dict(c["proj"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        torch.set_rng_state(c["cpu"])
        torch.cuda.set_rng_state(c["cuda"])
        return c

    if ckpts and not smoke:
        ck = resume(ckpts[-1])
        step, epoch0, offset, history = (
            ck["step"],
            ck["epoch"],
            ck["offset"],
            ck["history"],
        )
        resume_skipped = ck["skipped"]
        del ck
    before = params[1].detach().clone()
    for epoch in range(epoch0, epochs):
        eng.model.train()
        order = np.random.default_rng(2026 + epoch).permutation(len(pages))
        seen = skipped = tokens = 0
        start = time.monotonic()
        idx = offset if epoch == epoch0 else 0
        if idx:
            skipped = resume_skipped
        while idx < len(order):
            batch = []
            while len(batch) < 16 and idx < len(order):
                item = example(pages[order[idx]], notes, eng.prompt, epoch)
                idx += 1
                if item is None:
                    skipped += 1
                else:
                    batch.append(item)
            if not batch:
                break
            maxlen = max(len(a) + len(b) - 1 for a, b, _ in batch)
            for attempt in range(6):
                opt.zero_grad(set_to_none=True)
                losses = []
                for item in batch:
                    loss = eng.loss(item)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("SFT loss")
                    losses.append(loss.item())
                    scaler.scale(loss / len(batch)).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                old = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old and torch.isfinite(norm):
                    break
                print("FP16 retry", old, scaler.get_scale(), flush=True)
            else:
                raise FloatingPointError("repeated gradient overflow")
            sched.step()
            step += 1
            seen += len(batch)
            tokens += sum(len(a) + len(b) - 1 for a, b, _ in batch)
            elapsed = time.monotonic() - start
            rec = dict(
                epoch=epoch,
                update=step,
                index=idx,
                total=len(order),
                loss=float(np.mean(losses)),
                grad=norm.item(),
                max_tokens=maxlen,
                seconds=elapsed,
                samples_s=seen / elapsed,
                tokens_s=tokens / elapsed,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            with (d / "training_metrics.csv").open("a") as f:
                if f.tell() == 0:
                    print(",".join(rec), file=f)
                print(",".join(map(str, rec.values())), file=f)
            if smoke or step % 10 == 0 or step == 1:
                space()
                print(d, rec, flush=True)
                save(d / "progress.json", rec)
            if step % 200 == 0 or (smoke and step == 4):
                space()
                path = d / f"step-{step:07}.pt"
                tmp = d / "checkpoint.tmp"
                torch.save(
                    dict(
                        lora=get_peft_model_state_dict(eng.model),
                        proj=(
                            eng.project.state_dict()
                            if eng.project is not None
                            else None
                        ),
                        opt=opt.state_dict(),
                        sched=sched.state_dict(),
                        scaler=scaler.state_dict(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                        epoch=epoch,
                        step=step,
                        skipped=skipped,
                        offset=idx,
                        history=history,
                    ),
                    tmp,
                )
                tmp.replace(path)
                for oldpath in sorted(d.glob("step-*.pt"))[:-2]:
                    oldpath.unlink()
                if smoke:
                    resume(path)
        if smoke:
            assert step >= 4 and not torch.equal(params[1], before)
        eng.model.eval()
        dest = d / f"epoch-{epoch}"
        dest.mkdir(exist_ok=True)
        eng.dump(dest)
        eng.load(dest)
        subset = sample(val, 32 if smoke else 256)
        rows = run_parts(
            eng,
            dest / "validation",
            "main",
            subset,
            notes,
            limit,
            f"{kind}-{epoch}-{step}",
        )
        if smoke:
            assert (
                all(r["route"] in ("ok", "single", "budget") for r in rows)
                and sum(r["route"] == "ok" for r in rows) >= 31
            )
        metrics = metric(df, rows)
        history.append(
            dict(epoch=epoch, **metrics, used=idx - skipped, skipped=skipped)
        )
        save(d / "sft_coverage.json", history)
        print(d, history[-1], flush=True)
    picked = max(history, key=lambda x: (x["NDCG@10"], x["MRR@10"]))
    eng.load(d / f"epoch-{picked['epoch']}")
    return picked


def main(scene, kind, precision):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and torch.cuda.device_count() == 1
    root = ROOTOUT / (f"g1-{scene}" if kind == "g1" else "g2-search" / Path(kind))
    root.mkdir(parents=True, exist_ok=True)
    d = root / precision
    d.mkdir(exist_ok=True)
    stage("prepare", scene=scene, kind=kind, precision=precision)
    settings = json.loads((G0 / scene / "prompt_config.json").read_text())
    (val, test, train), notes, df, meta = prepare(scene, training=True)
    assert meta["upstream"] == settings["upstream"]
    assert len(train) == (21270 if scene == "search" else 40108)
    frozen(
        d / "config.json",
        dict(
            scene=scene,
            kind=kind,
            revision=REV,
            precision=precision,
            g0=settings,
            hash=json.loads((E1[scene] / "manifest.json").read_text())["hash"],
            requests=len(train),
        ),
    )
    source = ROOTOUT / "g1-search" / precision / "best"
    limit = settings["timeout_s"]
    print("inputs", scene, len(train), flush=True)
    torch.manual_seed(2026)
    eng = Adapter(kind, precision == "nf4", settings["backend"], source)
    print("loaded LoRA", sum(p.numel() for p in eng.params()), flush=True)
    if not (d / "smoke.done").exists():
        stage("smoke", scene=scene, kind=kind)
        # Include the longest fitting page from a deterministic length sweep.
        subset = sample(train, 512)
        good = [
            (len(x[0]), i)
            for i, p in enumerate(subset)
            if (x := example(p, notes, eng.prompt, 0))
        ]
        pick = [max(good)[1], min(good)[1]]
        pick.extend(i for _, i in good if i not in pick)
        fresh = {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(eng.model).items()
        }
        proj = (
            {k: v.detach().cpu().clone() for k, v in eng.project.state_dict().items()}
            if eng.project
            else None
        )
        learn(
            eng,
            [subset[i] for i in pick[:64]],
            notes,
            df,
            val,
            d / "smoke",
            kind,
            limit,
            True,
        )
        set_peft_model_state_dict(eng.model, fresh)
        if proj:
            eng.project.load_state_dict(proj)
        (d / "smoke.done").touch()
        gc.collect()
        torch.cuda.empty_cache()
    if not (d / "best.done").exists():
        stage("training", scene=scene, kind=kind)
        picked = learn(eng, train, notes, df, val, d, kind, limit, False)
        eng.dump(d / "best")
        save(d / "best.done", picked)
    eng.load(d / "best")
    eng.model.eval()
    for name, pages in [("validation", val), ("test", test)]:
        space()
        stage(name, scene=scene, kind=kind)
        rows = run_parts(eng, d / name, "main", pages, notes, limit, str(d))
        save(d / (name + ".json"), metric(df, rows))
    if kind == "g1" and scene == "search":
        with eng.model.disable_adapter():
            rows = run_parts(
                eng, d / "zero_validation", "main", val, notes, limit, "zero-validation"
            )
            save(d / "zero_validation.json", metric(df, rows))
    if os.getenv("SFT_MASK"):
        for rate in [0.1, 0.3, 0.5]:
            eng.rate = rate
            run_parts(eng, d / f"mask-{rate}", "main", test, notes, limit, str(rate))
        (d / "mask.done").touch()
    save(root / "selected.json", dict(precision=precision))
    (d / "complete").touch()


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except torch.cuda.OutOfMemoryError:
        import traceback

        traceback.print_exc()
        sys.exit(42)
