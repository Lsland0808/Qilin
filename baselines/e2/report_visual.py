def report(out, pages, notes, minimum):
    notes.to_parquet(out / "note_index.parquet", index=False)
    notes[~notes.valid].to_parquet(out / "failures.parquet", index=False)
    df = pages.merge(
        notes, left_on="pid", right_on="note_idx", how="left", validate="m:1"
    )
    if df.valid.isna().any() or len(df) != len(pages):
        raise ValueError("coverage")
    scene = "Search" if "cover" in df else "Rec"
    detail = ""
    if scene == "Rec":
        reuse = notes.groupby(["reuse", "status"]).size().rename("notes").reset_index()
        reuse.to_csv(out / "reuse.csv", index=False)
        detail = f"复用 Search 有效向量 {(notes.search_row >= 0).sum():,} 条，详见 reuse.csv。"
    else:
        diff = df[df.cover != df.valid].copy()
        detail = f"与 E1 封面标记不一致的曝光有 {len(diff):,} 条，逐条原因见 cover_disagreements.parquet。"
        diff["reason"] = diff.status.replace({"ok": "readable_now"})
        diff.to_parquet(out / "cover_disagreements.parquet", index=False)
    rows = []
    import pandas as pd

    for cols in [[], ["fold"], ["note_type"], ["fold", "note_type"]]:
        for k, g in df.groupby(cols, dropna=False) if cols else [((), df)]:
            row = dict(zip(cols, k if isinstance(k, tuple) else (k,)))
            unique = g.drop_duplicates("pid")
            rows.append(
                dict(
                    **row,
                    notes=len(unique),
                    note_missing=1 - unique.valid.mean(),
                    exposures=len(g),
                    exposure_missing=1 - g.valid.mean(),
                )
            )
    table = pd.DataFrame(rows).fillna("ALL")
    table.to_csv(out / "coverage.csv", index=False)
    (out / "E2_Visual_Report.md").write_text(
        f"""# {scene} E2 冻结视觉缓存

{len(df):,} 条曝光全部映射至 {len(notes):,} 条笔记。真实封面编码成功率按笔记为 {notes.valid.mean():.2%}，按曝光为 {df.valid.mean():.2%}。{detail}

100 张重编码最低余弦相似度为 {minimum:.6f}。无效向量置零，白图向量单独存放。

## 分段与类型缺图率

```
{table.to_string(index=False)}
```
"""
    )
