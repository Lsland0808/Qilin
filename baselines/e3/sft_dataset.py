import numpy as np
import torch
from torch import nn
from fallback import restore


def example(page, notes, prompt, epoch):
    display = (
        np.random.default_rng([2026, page["qid"], epoch + 1])
        .permutation(len(page["pid"]))
        .tolist()
    )
    ids, _ = prompt.build(page, display, notes, True)
    if not ids or len(ids) > 4096:
        return None
    target = sorted(page["up"], key=lambda i: -page["click"][i])[:10]
    raw = ",".join(f"c{display.index(i)+1:03}" for i in target)
    assert restore(raw, display, page["up"])[0][: len(target)] == target
    answer = prompt.tok.encode(raw, add_special_tokens=False) + [
        prompt.tok.eos_token_id
    ]
    assert len(answer) <= 64
    return ids, answer, [page["pid"][i] for i in display]


def positions(tok, ids, n):
    # Find the canonical label followed by its explicit rank field.
    text = tok.decode(ids)
    anchors = []
    cursor = text.rindex("\n候选：\n")
    for i in range(n):
        label = f"\nc{i+1:03}"
        start = text.index(label + " | 上游排名 ", cursor)
        cursor = start + len(label)
        anchors.append(cursor)
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert encoded.input_ids == ids
    endmap = {b: j for j, (_, b) in enumerate(encoded.offset_mapping)}
    return [endmap[i] for i in anchors]


class Projector(nn.Module):
    def __init__(self, width, gated):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3584, 512), nn.GELU(), nn.Linear(512, width))
        self.gate = nn.Linear(width * 2, 1) if gated else None
        nn.init.normal_(self.net[-1].weight, std=0.0001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, token, v, valid):
        r = self.net(v.float())
        if self.gate is not None:
            r = r * torch.sigmoid(self.gate(torch.cat([token.float(), r], -1)))
        return r.masked_fill(~valid[:, None], 0)
