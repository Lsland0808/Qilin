import lightgbm as lgb


def train(x, df, cfg, folder):
    def dataset(mask):
        part = df[mask]
        return lgb.Dataset(
            x[mask],
            label=part.y.astype(int),
            group=part.groupby("qid", sort=False).size().to_numpy(),
        )

    valid = dataset(df.fold == "E")
    fit = dataset(df.fold.isin(["B", "C", "D", "smoke_train"]) & (df.n > 0))
    model = lgb.train(
        dict(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[10],
            learning_rate=cfg["tree_lr"],
            num_leaves=cfg["leaves"],
            seed=2026,
            verbosity=-1,
            num_threads=6,
        ),
        fit,
        cfg["trees"],
        valid_sets=[valid],
        callbacks=[lgb.early_stopping(cfg["tree_patience"])],
    )
    model.save_model(str(folder / "model.txt"))
    return model
