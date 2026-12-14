"""Opt-in local document checkpoints. These contain recoverable document tokens."""
import hashlib
import json
from pathlib import Path
import re
import secrets
import time

from weight_cache import identity, sha256, sources

STORE = Path(__file__).resolve().parents[1] / "models" / ".llmcpu-context"
FORMAT = "llmcpu-document-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prefix_tokens(client, make_request):
    """Find a chat-template prefix without ever seeing a user's question."""
    def tokens(marker):
        payload = make_request(marker)
        rendered = client.json("/apply-template", payload)["prompt"]
        if marker not in rendered:
            raise ValueError("The chat template did not include the document query.")
        return client.json("/tokenize", dict(content=rendered, add_special=True,
                                            parse_special=True))["tokens"]

    # Two different leading words protect the tokenization boundary. If a
    # tokenizer joins the final newline with a word, leave that token out.
    first, second = tokens("Antelope"), tokens("Zebra")
    for i, (a, b) in enumerate(zip(first, second)):
        if a != b:
            if i < 2:
                raise ValueError("No common document prefix in the chat template.")
            return first[:i]
    raise ValueError("Cannot separate the question from the document prefix.")


def state_path(folder, manifest):
    # The server accepts file names only. Never use a path from the manifest.
    signature = manifest["sha256"]
    if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise ValueError("Invalid local document checkpoint name.")
    return folder / (signature + ".bin")


def restore(client, index, count):
    manifest = json.loads(index.read_text(encoding="utf-8"))
    path = state_path(index.parent, manifest)
    if (manifest.get("key") != index.stem or manifest.get("tokens") != count or
            manifest.get("bytes") != path.stat().st_size or sha256(path) != manifest["sha256"]):
        raise ValueError(f"Document checkpoint verification failed at {index}. Omit --cache-document to bypass it.")
    result = client.json("/slots/0?action=restore", dict(filename=path.name))
    if result["n_restored"] != count or result["n_read"] != manifest["bytes"]:
        raise RuntimeError("The server restored an incomplete document checkpoint.")
    return manifest["bytes"]


def save(client, index, ids):
    # Evaluate only the prefix. No question, response or conversation is
    # submitted. Disable any accidental reuse of a previous conversation.
    data = dict(prompt=ids, cache_prompt=False, n_predict=0, id_slot=0, temperature=0)
    processed = client.json("/completion", data)
    if processed.get("truncated") or processed.get("tokens_evaluated", len(ids)) != len(ids):
        raise RuntimeError("The server did not evaluate the complete document.")
    name = secrets.token_hex(16)
    stage = index.parent / (name + ".bin")
    tmp = index.parent / (name + ".json")
    try:
        result = client.json("/slots/0?action=save", dict(filename=stage.name))
        size = stage.stat().st_size
        if result["n_saved"] != len(ids) or result["n_written"] != size or not size:
            raise RuntimeError("Unexpected document checkpoint length. No checkpoint was published.")
        manifest = dict(key=index.stem, tokens=len(ids), bytes=size, sha256=sha256(stage))
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Publish the verified state's content hash before its index. Two
        # independent writers cannot expose a partially written checkpoint.
        stage.replace(state_path(index.parent, manifest))
        tmp.replace(index)
        return size
    finally:
        stage.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def prepare(client, model, make_request):
    start = time.perf_counter()
    ids = prefix_tokens(client, make_request)
    key = digest([FORMAT, sources(model), identity(client.binary), client.settings, ids])
    index = client.prefix_dir / (key + ".json")
    reused = index.is_file()
    size = restore(client, index, len(ids)) if reused else save(client, index, ids)
    return dict(restored=reused, tokens=len(ids), bytes=size, wall_s=time.perf_counter()-start)
