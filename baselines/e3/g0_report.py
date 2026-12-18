from collections import Counter
import json
import numpy as np
import pandas as pd
from prepare_inputs import E1, E2, score, METRICS, bootstrap


def percentiles(values):
    if not len(values):
        return {}
    return dict(zip(["P50", "P95", "P99"], np.percentile(values, [50, 95, 99])))


def make_report(scene, dest, test, pages, results, meta):
    keyed = {p["qid"]: p for p in pages}
    upstream = meta["upstream"]
    tables = {"G0-0": score(test, -test.idx), "G0-1": score(test, test[upstream])}

    def aligned(path, key):
        frame = pd.read_parquet(path).set_index("candidate_id", verify_integrity=True)
        assert len(frame) == len(test)
        return score(test, frame.loc[test.candidate_id, key].to_numpy())

    tables["G0-2"] = aligned(E1[scene] / "tree_2026/predictions.parquet", "score")
    e2 = E2[scene]
    selection = "未完成"
    if (e2 / "complete").exists():
        l = pd.read_csv(e2 / "latency.csv")
        selection = l.groupby("model").val.mean().idxmax()
        preds = [
            aligned(e2 / f"{selection}-{seed}" / "predictions.parquet", "0")
            for seed in [2026, 2027, 2028]
        ]
        tables["G0-3"] = sum(preds) / len(preds)
    valid = []
    fallback = []
    timing = []
    sensitivity = []
    rows = []
    main = {r["qid"]: r for r in results["main"]}
    assert set(main) == set(keyed)
    for mode, records in results.items():
        byid = {r["qid"]: r for r in records}
        assert len(records) == len(byid)
        frame = test[test.qid.isin(byid)].copy()
        ranks = []
        for q, g in frame.groupby("qid"):
            r = byid[q]
            p = keyed[q]
            assert g.candidate_id.tolist() == p["instances"] and sorted(
                r["order"]
            ) == list(range(len(g)))
            ranks.extend(np.argsort(r["order"]) + 1)
            if mode == "permute":
                a = main[q]["order"][:10]
                b = r["order"][:10]
                sensitivity.append(
                    dict(
                        qid=q,
                        same_top1=a[:1] == b[:1],
                        overlap=len(set(a) & set(b)) / max(1, len(a)),
                        same_top10=a == b,
                        main_route=main[q]["route"],
                        perm_route=r["route"],
                    )
                )
        frame["rank"] = ranks
        frame["route"] = frame.qid.map({q: r["route"] for q, r in byid.items()})
        frame["mode"] = mode
        rows.append(
            frame[["mode", "qid", "candidate_id", "pid", "idx", "rank", "route"]]
        )
        tables["G0-4" if mode == "main" else mode] = score(frame, -frame["rank"])
        count = Counter(r["route"] for r in records)
        n = len(records)
        eligible = n - count["single"] - count["empty"]
        attempted = eligible - count["budget"]
        valid.append(
            dict(
                mode=mode,
                requests=n,
                eligible=eligible,
                attempted=attempted,
                raw_valid=count["ok"],
                raw_valid_rate=count["ok"] / max(1, attempted),
                final_valid_rate=1,
                fallback_rate=(eligible - count["ok"]) / n,
                duplicate_rate=count["duplicate"] / n,
                out_of_range_rate=count["range"] / n,
                incomplete_rate=count["incomplete"] / n,
                timeout_rate=count["timeout"] / n,
                budget_rate=count["budget"] / n,
                oom_rate=count["oom"] / n,
            )
        )
        fallback.extend(
            dict(mode=mode, reason=k, count=v, rate=v / n) for k, v in count.items()
        )
        elapsed = sum(r["latency_ms"] for r in records) / 1000
        for name in [
            "latency_ms",
            "ttft_ms",
            "decode_ms",
            "input_tokens",
            "output_tokens",
        ]:
            values = [
                len(r["tokens"]) if name == "output_tokens" else r[name]
                for r in records
                if name == "output_tokens" or r[name] is not None
            ]
            timing.append(
                dict(
                    mode=mode,
                    field=name,
                    count=len(values),
                    **percentiles(values),
                    requests_s=n / elapsed,
                    tokens_s=sum(len(r["tokens"]) for r in records) / elapsed,
                    peak_MiB=max(r["peak_mib"] for r in records),
                    elapsed_s=elapsed,
                )
            )
    pd.concat(rows).to_parquet(dest / "predictions.parquet", index=False)
    with (dest / "raw_generations.jsonl").open("w") as stream:
        for mode, records in results.items():
            for r in records:
                ids = keyed[r["qid"]]["instances"]
                stream.write(
                    json.dumps(
                        dict(
                            mode=mode,
                            **r,
                            display_ids=[ids[i] for i in r["display"]],
                            ordered_candidate_ids=[ids[i] for i in r["order"]],
                            valid=r["route"] == "ok",
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    summary = []
    pairs = []
    slices = []
    group = test.groupby("qid")
    bucket = pd.DataFrame(
        dict(
            length=pd.cut(
                group.size(), [0, 10, 30, np.inf], labels=["1-10", "11-30", "31+"]
            ),
            content=group.note_type.apply(lambda v: ",".join(sorted(set(map(str, v))))),
            history=pd.cut(
                pd.Series({q: len(p["hist"]) for q, p in keyed.items()}),
                [-1, 0, 3, 6, 10],
            ),
            disagreement=pd.cut(
                group.disagreement.first(), [-np.inf, 0.25, 0.75, np.inf]
            ),
            compression=pd.Series(
                {q: str(r["compression"][:3]) for q, r in main.items()}
            ),
            route=pd.Series({q: r["route"] for q, r in main.items()}),
        )
    )
    primary = tables["G0-4"]
    for name, table in tables.items():
        for scope, part in [
            ("full" if len(table) == len(primary) else "sample", table),
            ("first1000", table.loc[table.index < 1000]),
            ("generated", table.loc[bucket.route.reindex(table.index) == "ok"]),
        ]:
            if len(part):
                summary.append(
                    dict(
                        model=name,
                        scope=scope,
                        count=len(part),
                        **part.mean().to_dict(),
                    )
                )
        for col in bucket:
            for label, part in table.groupby(bucket[col], observed=True, dropna=False):
                slices.append(
                    dict(
                        model=name,
                        field=col,
                        bucket=str(label),
                        count=len(part),
                        **part.mean().to_dict(),
                    )
                )
        if name == "G0-4":
            continue
        paired = primary.loc[table.index]
        if len(table) < len(primary):
            summary.append(
                dict(
                    model="G0-4",
                    scope="paired_" + name,
                    count=len(table),
                    **paired.mean().to_dict(),
                )
            )
        d = (paired - table).to_numpy()
        lo, hi = bootstrap(d, 10000)
        for metric, avg, l, h in zip(METRICS, d.mean(0), lo, hi):
            pairs.append(
                dict(
                    model="G0-4",
                    reference=name,
                    count=len(table),
                    metric=metric,
                    delta=avg,
                    low=l,
                    high=h,
                )
            )
    for file, items in [
        ("summary", summary),
        ("paired_bootstrap", pairs),
        ("validity", valid),
        ("fallback", fallback),
        ("latency", timing),
        ("slices", slices),
        ("order_sensitivity", sensitivity),
    ]:
        pd.DataFrame(items).to_csv(dest / (file + ".csv"), index=False)
    lines = [
        f"## {scene}",
        f"共 {len(primary)} 请求，{len(test)} 个候选。共同上游为 {upstream}，E2 验证集选择为 {selection}。",
        "G0-0 至 G0-4 依次为日志、共同上游、LambdaMART、可用的 E2 和约束生成。E2 使用额外信息，仅作参考。",
        "|方法|NDCG@10|MRR@10|MAP@10|",
        "|---|---:|---:|---:|",
    ]
    for row in summary:
        if row["scope"] == "full":
            lines.append(
                "|"
                + row["model"]
                + "|"
                + "|".join(f"{row[m]:.6f}" for m in METRICS[:3])
                + "|"
            )
    lines.append(
        f"\n主实验原始生成合法率 {valid[0]['raw_valid_rate']:.2%}，全请求回退率 {valid[0]['fallback_rate']:.2%}。含回退的 P99 为 {timing[0]['P99']:.1f} ms。"
    )
    for p in pairs:
        if p["metric"] == "NDCG@10":
            verdict = (
                "提升"
                if p["low"] > 0
                else "下降" if p["high"] < 0 else "未检出明确差异"
            )
            lines.append(
                f"- G0-4 相对 {p['reference']} {verdict}，差值 {p['delta']:+.5f}，95% 区间 [{p['low']:.5f}, {p['high']:.5f}]。"
            )
    lines.append(
        "\nH3 的成本收益判断还需同口径延迟对照及 G1。以上比较保留所有回退，诊断组使用配对样本。"
    )
    text = "\n".join(lines) + "\n"
    (dest / "E3_G0_Report.md").write_text(text)
    return text
