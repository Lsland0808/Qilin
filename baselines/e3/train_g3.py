import sys, os, math, time, shutil
import torch
from train_lora import (
    Adapter,
    metric,
    prepare,
    sample,
    example,
    get_cosine_schedule_with_warmup,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from evaluate_sft import report
from g3_core import combine, batches, SCENES
from queue_g3 import OUT, G1, COUNTS, read, g


def update(eng, params, opt, scaler, items, decouple):
    n = sum(map(len, items))
    assert n
    for attempt in range(6):
        losses = []
        for i, group in enumerate(items):
            opt.zero_grad(set_to_none=True)
            for item in group:
                loss = eng.loss(item)
                if not torch.isfinite(loss):
                    raise FloatingPointError("loss")
                losses.append(loss.item())
                scaler.scale(loss / n).backward()
            if not group:
                for p in params:
                    p.grad = torch.zeros_like(p)
            if i == 0:
                first = [p.grad for p in params]
        # Both scenes share the same AMP scale. Check overflow before eigendecomposition.
        if not torch.stack(
            [torch.isfinite(t).all() for t in first + [p.grad for p in params]]
        ).all():
            scaler.update(new_scale=scaler.get_scale() / 2)
            continue
        stats = combine(params, first, decouple)
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        return dict(
            loss=sum(losses) / n,
            norm=norm.item(),
            counts=list(map(len, items)),
            **stats,
        )
    raise FloatingPointError("repeated overflow")


def learn(eng, data, d, decouple, smoke):
    params = eng.params()
    before = params[1].detach().clone()
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    epochs = 1 if smoke else 2
    sizes = [len(data[s][0][2]) for s in SCENES]
    steps = math.ceil(sum(sizes) / 16)
    sched = get_cosine_schedule_with_warmup(
        opt, 0 if smoke else int(0.03 * steps * epochs), steps * epochs
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=64.0)
    path = d / "last.pt"

    def restore():
        c = torch.load(path, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(eng.model, c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        torch.set_rng_state(c["cpu"])
        torch.cuda.set_rng_state(c["cuda"])
        return c["step"], c["history"], c["used"]

    start, history, used = restore() if path.exists() and not smoke else (0, [], [0, 0])
    t = time.monotonic()
    for epoch in range(len(history), epochs):
        eng.model.train()
        for j, indices in enumerate(batches(*sizes, epoch)):
            step = epoch * steps + j + 1
            if step <= start:
                continue
            items = []
            for i, s in enumerate(SCENES):
                (_, _, pages), notes, _, _ = data[s]
                group = [
                    x
                    for k in indices[i]
                    if (x := example(pages[k], notes, eng.prompt, epoch))
                ]
                used[i] += len(group)
                items.append(group)
            stats = update(eng, params, opt, scaler, items, decouple)
            sched.step()
            if smoke or step % 10 == 0 or step == start + 1 or j + 1 == steps:
                g.stage(
                    "smoke" if smoke else "training",
                    epoch=epoch,
                    step=step,
                    total=steps * epochs,
                    used=used,
                    seconds=time.monotonic() - t,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    **stats,
                )
            if step % 200 == 0 or j + 1 == steps:
                if shutil.disk_usage(d).free < 100 * 2**30:
                    raise RuntimeError("disk space")
                tmp = d / "checkpoint.tmp"
                torch.save(
                    dict(
                        model=get_peft_model_state_dict(eng.model),
                        opt=opt.state_dict(),
                        sched=sched.state_dict(),
                        scaler=scaler.state_dict(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                        step=step,
                        history=history,
                        used=used,
                    ),
                    tmp,
                )
                tmp.replace(path)
                if smoke:
                    expected = params[1].detach().clone()
                    assert (
                        step == 4
                        and sum(used) == 64
                        and not torch.equal(expected, before)
                    )
                    with torch.no_grad():
                        params[1].zero_()
                    assert restore()[0] == step and torch.equal(expected, params[1])
        eng.model.eval()
        dest = d / f"epoch-{epoch}"
        eng.dump(dest)
        eng.load(dest)
        scores = []
        for s in SCENES:
            (val, _, _), notes, df, cfg = data[s]
            rows = g.run_parts(
                eng,
                dest / s,
                "main",
                sample(val, 32 if smoke else 256),
                notes,
                cfg["timeout_s"],
                str(dest),
            )
            if smoke:
                assert sum(r["route"] == "ok" for r in rows) >= 31 and all(
                    r["route"] in ("ok", "single", "budget") for r in rows
                )
            scores.append(metric(df, rows)["NDCG@10"])
        history.append(
            dict(epoch=epoch, used=used, scores=scores, macro=sum(scores) / 2)
        )
        g.save(d / "history.json", history)
        used = [0, 0]
    best = max(history, key=lambda h: h["macro"])
    eng.load(d / f"epoch-{best['epoch']}")
    eng.dump(d / "best")
    g.save(d / "best.json", best)


def evaluate(eng, data, d, kind):
    eng.load(d / "best")
    eng.model.eval()
    docs = [f"# G3 {kind}"]
    for s in SCENES:
        (val, test, _), notes, df, cfg = data[s]
        folder = d / s
        folder.mkdir(exist_ok=True)
        g.frozen(folder / "config.json", dict(g0=cfg))
        for split, pages in [("validation", val), ("test", test)]:
            rows = g.run_parts(
                eng, folder / split, "main", pages, notes, cfg["timeout_s"], str(d)
            )
            g.save(
                folder / (split + ".json"), dict(count=len(rows), **metric(df, rows))
            )
        refs = {}
        root = G1 / f"g1-{s}"
        if (root / "selected.json").exists():
            ref = root / read(root / "selected.json")["precision"]
            if (ref / "complete").exists():
                refs["G1"] = ref / "test"
        if kind == "decoupled":
            refs["G3-shared"] = OUT / "shared" / s / "test"
        docs.append(report(s, folder, "G3-" + kind, references=refs))
    g.atomic(d / "report.md", "\n".join(docs))


def main(kind, mode):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    root = OUT / kind
    g.OUT = root
    smoke = mode == "smoke"
    d = root / "smoke" if smoke else root
    d.mkdir(exist_ok=True)
    data = {}
    inputs = read(OUT / "manifest.json")["inputs"]
    for s in SCENES:
        g.stage("prepare", scene=s, mode=mode)
        sets, notes, df, meta = prepare(s, training=True)
        cfg = inputs[s]["g0"]
        assert (
            cfg["backend"] == "sdpa"
            and meta["upstream"] == cfg["upstream"]
            and len(sets[2]) == COUNTS[s]
        )
        g.frozen(
            OUT / (s + "-pages.json"),
            dict(pages=g.checksum(sets), notes=g.checksum(sorted(notes.items()))),
        )
        data[s] = (sets, notes, df, cfg)
    torch.manual_seed(2026)
    eng = Adapter("g1", False, "sdpa", None)
    if smoke:
        for s, count in zip(SCENES, (22, 42)):
            sets, notes, _, _ = data[s]
            subset = sample(sets[2], 256)
            good = [
                (len(x[0]), i)
                for i, p in enumerate(subset)
                if (x := example(p, notes, eng.prompt, 0))
            ]
            assert len(good) >= count
            sets[2] = [
                subset[i]
                for _, i in sorted(good, reverse=True)[:1]
                + [v for v in good if v != max(good)][: count - 1]
            ]
    if smoke or not (d / "best.json").exists():
        learn(eng, data, d, kind == "decoupled", smoke)
    if smoke:
        (root / "smoke.done").touch()
    else:
        evaluate(eng, data, d, kind)
    g.stage("smoke_passed" if smoke else "evaluated")


if __name__ == "__main__":
    main(*sys.argv[1:])
