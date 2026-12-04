"""Move aside checkpoints damaged by a power loss, so training resumes from the last intact one.

For each run whose final adapter is missing (or unreadable), checkpoints are checked newest first;
a damaged one is moved to checkpoints/_corrupt/<run>__<ckpt>__<time> and the next older one is checked.
Checks: trainer_state.json parses, adapter safetensors loads, every torch .pt/.pth/.bin passes a zip CRC test.

Run from the project root:  .venv-lf/Scripts/python scripts/check_checkpoints.py <run> [<run> ...]
"""
import glob, json, os, shutil, sys, time, zipfile

from safetensors.torch import load_file


def problems(d, final=False):
    out = []
    if not final:
        try:
            json.load(open(f"{d}/trainer_state.json", encoding="utf-8"))
        except Exception as e:
            out.append(f"trainer_state.json: {e!r}")
    try:
        load_file(f"{d}/adapter_model.safetensors")
    except Exception as e:
        out.append(f"adapter_model.safetensors: {e!r}")
    if not final:
        for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin"):
            try:
                with zipfile.ZipFile(f"{d}/{f}") as z:
                    bad = z.testzip()
                if bad:
                    out.append(f"{f}: bad CRC in {bad}")
            except Exception as e:
                out.append(f"{f}: {e!r}")
    return out


def move_aside(path, run):
    dst = f"checkpoints/_corrupt/{run}__{os.path.basename(path)}__{time.strftime('%Y%m%d-%H%M%S')}"
    os.makedirs("checkpoints/_corrupt", exist_ok=True)
    shutil.move(path, dst)
    print(f"  moved {path} -> {dst}")


for run in sys.argv[1:]:
    root = f"checkpoints/{run}"
    if not os.path.isdir(root):
        continue
    final = f"{root}/adapter_model.safetensors"
    if os.path.exists(final):
        p = problems(root, final=True)
        if not p:
            continue
        print(f"{run}: final adapter damaged ({p[0]})")
        move_aside(final, run)
    ckpts = sorted(glob.glob(f"{root}/checkpoint-*"), key=lambda c: int(c.rsplit("-", 1)[1]), reverse=True)
    for c in ckpts:
        p = problems(c)
        if not p:
            print(f"{run}: resume from {os.path.basename(c)} (intact)")
            break
        print(f"{run}: {os.path.basename(c)} damaged: {'; '.join(p)}")
        move_aside(c, run)
    else:
        if ckpts:
            print(f"{run}: no intact checkpoint left, will train from scratch")
