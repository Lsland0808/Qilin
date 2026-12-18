from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, subprocess

MODEL = Path("/root/lixuanlin/models/Qwen2.5-3B-Instruct")
REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
FILES = {
    "LICENSE": "ed317377ac0abff39f17eec693ce664f4b8152af",
    "config.json": "51b83fbd4e2d363b60235b9c8d494046a83c1cbf",
    "generation_config.json": "bf077f03dc569cfb8a90b3ec1ad20365a620bad6",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "model-00001-of-00002.safetensors": "67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
    "model-00002-of-00002.safetensors": "a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d",
    "model.safetensors.index.json": "38047c6284a25427043f0ab040f623a2a20dd093",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "07bfe0640cb5a0037f9322287fbfc682806cf672",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}


def valid(p, h):
    digest = (
        hashlib.sha256()
        if len(h) == 64
        else hashlib.sha1(f"blob {p.stat().st_size}\0".encode())
    )
    with p.open("rb") as f:
        for block in iter(lambda: f.read(8388608), b""):
            digest.update(block)
    return digest.hexdigest() == h


def fetch(name):
    p = MODEL / name
    h = FILES[name]
    if p.exists() and valid(p, h):
        return
    for host in ["hf-mirror.com", "huggingface.co", "www.modelscope.cn"]:
        rev = "master" if "modelscope" in host else REV
        prefix = "models/" if "modelscope" in host else ""
        url = f"https://{host}/{prefix}Qwen/Qwen2.5-3B-Instruct/resolve/{rev}/{name}"
        part = MODEL / (name + "." + host + ".partial")
        print("fetch", host, name, flush=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "10",
                "--speed-limit",
                "1024",
                "--speed-time",
                "45",
                "--retry",
                "2",
                "-C",
                "-",
                "-o",
                str(part),
                url,
            ]
        )
        if part.exists() and valid(part, h):
            part.replace(p)
            print("verified", name, flush=True)
            return
    raise RuntimeError("unverified " + name)


if __name__ == "__main__":
    MODEL.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, FILES))
