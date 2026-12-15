"""One-time offline CPU layout preparation. Leaves each source GGUF untouched."""
import argparse
import time

import prepare_dense
import prepare_palette
from local import cpu_options, exact_layout, resolve_model, running, runtime
from weight_cache import check, prepare


def extra_files(model, verify):
    """Prepare only the files actually read by the selected reversible preset."""
    _, palette, dense = exact_layout(model)
    if palette:
        if verify or prepare_palette.location(model, joint=True).exists():
            _, mask = prepare_palette.verify(model, full=True, joint=True)
            print(f"Verified every code and scale in {mask.bit_count()} Inkling expert matrices.", flush=True)
        else:
            binary = runtime("cpu", None, {})
            prepare_palette.prepare(model, binary.with_name("pack-palette"+binary.suffix), joint=True)
    if dense:
        if verify or prepare_dense.location(model, dense).exists():
            prepare_dense.verify(model, dense, full=True)
            print(f"Verified every coefficient in the Qwen4 {dense} layout.", flush=True)
        else:
            prepare_dense.prepare(model, dense)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="Local model aliases or GGUF paths")
    parser.add_argument("--verify", action="store_true", help="Hash all existing sources and packed files")
    parser.add_argument("--exact-pack", action="store_true", help="Include the measured reversible CPU layouts")
    args = parser.parse_args()
    for name in args.models:
        model = resolve_model(name)
        if args.exact_pack:
            exact_layout(model)  # reject unsupported models before building a pack
        print(model.name, flush=True)
        start = time.perf_counter()

        def load(folder):
            threads, mask = cpu_options(model, None, None)
            with running(model, "cpu", threads, 4096, mask=mask, weights="packed",
                         create=folder, one_shot=True) as client:
                print(f"Packed and ready in {client.setup:.2f}s", flush=True)
            return client.evidence

        path = check(model, full=True) if args.verify else prepare(model, load)
        print(f"{path} ({time.perf_counter()-start:.2f}s)", flush=True)
        if args.exact_pack:
            extra_files(model, args.verify)


if __name__ == "__main__":
    main()
