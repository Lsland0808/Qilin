import re


def restore(raw, display, upstream, error=""):
    n = len(display)
    if len(set(display)) != n or sorted(display) != sorted(upstream):
        raise ValueError("instance mapping")
    if n <= 1:
        return upstream, "single" if n else "empty"
    if error:
        return upstream, error
    labels = raw.strip().split(",")
    if any(not re.fullmatch(r"c[0-9]{3}", x) for x in labels):
        return upstream, "format"
    ids = [int(x[1:]) - 1 for x in labels]
    if any(i < 0 or i >= n for i in ids):
        return upstream, "range"
    if len(ids) != len(set(ids)):
        return upstream, "duplicate"
    if len(ids) != min(n, 10):
        return upstream, "incomplete"
    top = [display[i] for i in ids]
    selected = set(top)
    return top + [i for i in upstream if i not in selected], "ok"
