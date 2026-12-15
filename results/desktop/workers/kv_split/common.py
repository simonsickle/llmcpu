"""Repository adapters used by the live, guest-specific measurements."""
from pathlib import Path
import sys

MODELS = {"smollm2-135m":49152,"granite-moe":49155,"qwen3-0.6b":151936,
          "qwen2.5-1.5b":151936,"qwen2.5-1.5b-q4-0":151936,"smollm2-135m-q4-0":49152}


def runtime(root):
    root = root.resolve()
    sys.path[:0] = [str(root/"scripts"),str(root/"tests")]
    import tune_workers as tune
    if Path(tune.__file__).resolve() != root/"scripts"/"tune_workers.py":
        raise ImportError("Specify the llmcpu repository with --repo")
    return tune


def guest(tune, model):
    plans, allowed = tune.plans(model)
    expected = {"default":dict(threads=4,mask=None), "one_pool":dict(threads=3,mask="0x15"),
                "split":dict(threads=3,mask="0x15",batch_threads=4,batch_mask="0x17",batch_min=128)}
    if sys.platform!="linux" or allowed!=list(range(5)) or plans!=expected:
        raise ValueError("Expected the guest launcher and its complete 0–4 allowance")
    order = tune.representatives(allowed)
    if order!=[0,2,4,1,3] or tune.cpu_cache.linux_worker_limit(24)!=4:
        raise ValueError("Unexpected guest topology")
    cpus = [int(v) for v in Path("/sys/fs/cgroup/cpu.max").read_text().split()]
    if ("0::/" not in Path("/proc/self/cgroup").read_text().splitlines() or
            len(cpus)!=2 or cpus[1]<=0 or cpus[0]!=4*cpus[1]):
        raise ValueError("Expected a four-CPU quota at the visible root")
    settings = dict(os4=plans["default"],os3=dict(threads=3,mask=None),
                    mask3=plans["one_pool"],mask4=dict(threads=4,mask="0x17"))
    return dict(available_cpus=allowed,visible_order=order,cpu_max=cpus,mask_policy="nested",settings=settings)
