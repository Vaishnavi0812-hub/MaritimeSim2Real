"""Backend for the dashboard: data status, background jobs, progress parsing, results and inference.

Nothing here imports streamlit, so it is unit-testable and reusable from scripts.
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # configs use paths relative to the project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim2real.data import real as REAL  # noqa: E402

RUNS = ROOT / "runs"
JOBS = RUNS / "_jobs"
CLASSES = ["cargo", "carrier", "cruise", "military", "tanker"]
CLASS_ICON = {"cargo": "📦", "carrier": "🚗", "cruise": "🛳️", "military": "⚓", "tanker": "🛢️"}
CLASS_NOTE = {"cargo": "container / bulk", "carrier": "vehicle carrier (Ro-Ro)", "cruise": "passenger liner",
              "military": "warships & aircraft carriers", "tanker": "oil / chemical tanker"}

# ------------------------------------------------------------------ presets
PRESETS: Dict[str, Dict] = {
    "real_lite": dict(
        label="Real ships · Fast demo", config="configs/real_lite_cpu.yaml", needs=["synthetic_gos", "real_lite"],
        eta="≈ 20 min on a laptop CPU",
        desc="1,400 real photos (200 unlabelled pool + 80 test per class). Best for a live demo."),
    "real_full": dict(
        label="Real ships · Full benchmark", config="configs/real_full_cpu.yaml", needs=["synthetic_gos", "real"],
        eta="≈ 2.5 h on CPU · ≈ 20 min on GPU",
        desc="All 6,252 real photos (4.7k unlabelled pool, 1.6k test). The headline numbers."),
    "real_human": dict(
        label="Real ships · You are the annotator", config="configs/real_human.yaml",
        needs=["synthetic_gos", "real_lite"], eta="≈ 20 min + your labelling",
        desc="Active learning asks YOU to label 12 photos per round on the Label page."),
    "real_gpu": dict(
        label="Real ships · ResNet-18 (GPU)", config="configs/real_gameofships.yaml",
        needs=["synthetic_gos", "real"], eta="≈ 30 min on an NVIDIA GPU",
        desc="The original paper setup: ImageNet ResNet-18 at 112 px."),
    "quick": dict(
        label="Synthetic smoke test", config="configs/quick.yaml", needs=["quick"], eta="≈ 2 min",
        desc="Tiny renders only (no real data). Checks the pipeline end-to-end."),
}

DATASETS = {
    "synthetic_gos": ("Synthetic source (procedural renderer)", "data/synthetic_gos/sim"),
    "real": ("Real target · full (Game of Ships)", "data/real"),
    "real_lite": ("Real target · lite subset", "data/real_lite"),
    "quick": ("Synthetic smoke-test set", "data/quick"),
}


def dataset_counts(key: str) -> Dict[str, Dict[str, int]]:
    return REAL.split_counts(str(ROOT / DATASETS[key][1]))


def dataset_ready(key: str) -> bool:
    c = dataset_counts(key)
    return bool(c) and sum(sum(v.values()) for v in c.values()) > 0


def preset_ready(name: str) -> Tuple[bool, List[str]]:
    missing = [d for d in PRESETS[name]["needs"] if not dataset_ready(d)]
    return not missing, missing


def kaggle_ready() -> bool:
    return REAL.kaggle_credentials_present()


def save_kaggle_token(raw) -> Path:
    """Accept either the new pasted API token string (Kaggle settings -> Create New Token, usually
    starting with KGAT_) -> ~/.kaggle/access_token, or a legacy kaggle.json -> ~/.kaggle/kaggle.json."""
    text = (raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)).strip()
    d = Path.home() / ".kaggle"
    d.mkdir(exist_ok=True)
    if text.startswith("{"):
        data = json.loads(text)
        if not {"username", "key"} <= set(data):
            raise ValueError("kaggle.json must contain 'username' and 'key'")
        p = d / "kaggle.json"
        p.write_text(json.dumps({"username": data["username"], "key": data["key"]}))
        return p
    if not re.fullmatch(r"[A-Za-z0-9_\-\.]{20,}", text):
        raise ValueError("that doesn't look like a Kaggle API token (copy it again from kaggle.com/settings)")
    p = d / "access_token"
    p.write_text(text)
    return p


def sample_images(root: str, cls: str, n: int, seed: int = 0) -> List[str]:
    d = ROOT / root / cls
    if not d.is_dir():
        return []
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), min(n, len(files)), replace=False) if files else []
    return [str(d / files[i]) for i in pick]


# --------------------------------------------------------------------- jobs
def _job_file(name: str) -> Path:
    return JOBS / f"{name}.json"


def start_job(name: str, args: List[str], meta: Optional[Dict] = None) -> Dict:
    """Launch ``python -u <args>`` detached, logging to runs/_jobs/<name>.log."""
    JOBS.mkdir(parents=True, exist_ok=True)
    log = JOBS / f"{name}.log"
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=flags, env=env)
    info = {"name": name, "pid": p.pid, "args": args, "log": str(log), "started": time.time(), **(meta or {})}
    _job_file(name).write_text(json.dumps(info, indent=2))
    return info


def job_info(name: str) -> Optional[Dict]:
    f = _job_file(name)
    if not f.exists():
        return None
    info = json.loads(f.read_text())
    info["running"] = _alive(info["pid"], info["started"])
    return info


def _alive(pid: int, started: float) -> bool:
    import psutil
    try:
        p = psutil.Process(pid)
        # guard against PID reuse: the process must have been created around our launch time
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and abs(p.create_time() - started) < 30
    except psutil.Error:
        return False


def stop_job(name: str) -> None:
    import psutil
    info = job_info(name)
    if not info or not info["running"]:
        return
    try:
        parent = psutil.Process(info["pid"])
        for c in parent.children(recursive=True):
            c.kill()
        parent.kill()
    except psutil.Error:
        pass


def read_log(path: str, tail: Optional[int] = None) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            txt = f.read()
    except FileNotFoundError:
        return ""
    txt = txt.replace("\r", "\n")
    if tail:
        txt = "\n".join([l for l in txt.splitlines() if l.strip()][-tail:])
    return txt


# ---------------------------------------------------------------- pipeline
def load_config(path: str) -> Dict:
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_job_config(cfg: Dict) -> str:
    JOBS.mkdir(parents=True, exist_ok=True)
    p = JOBS / f"{cfg['experiment']}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(p.relative_to(ROOT))


def plan(cfg: Dict) -> List[Tuple[str, int, str]]:
    """Ordered (checkpoint key, steps, human title) of every training stage the pipeline will run."""
    st, ex = cfg["stages"], cfg.get("experiments", {})
    out = [("source_only", st["source"]["steps"], "Synthetic-only baseline"),
           ("dr_fda", st["appearance"]["steps"], "Domain randomisation + Fourier DA")]
    if ex.get("align", True):
        out.append(("dr_fda_align", st["align"]["steps"], "Adversarial (CDAN) + CORAL alignment"))
    if ex.get("self_train", True):
        out.append(("uda_full", st["self_train"]["steps"], "Mean-teacher self-training"))
    a = cfg.get("active", {})
    n_final = 0
    if a.get("enabled", True):
        strats = [a.get("strategy", "hybrid")]
        if a.get("compare_random", True) and "random" not in strats:
            strats.append("random")
        for s in strats:
            for r in range(1, a.get("rounds", 3) + 1):
                out.append((f"active_{s}_r{r}", st["active"]["steps"], f"Active learning · {s} · round {r}"))
        n_final = a.get("rounds", 3) * a.get("budget_per_round", 10)
    b = cfg.get("baselines", {})
    if n_final:
        if b.get("target_fewshot", True):
            out.append((f"target_fewshot_{n_final}", st["fewshot"]["steps"], "Baseline · real labels only"))
        if b.get("source_finetune", True):
            out.append((f"source_finetune_{n_final}", st["finetune"]["steps"], "Baseline · classic fine-tuning"))
    if b.get("target_oracle", False):
        out.append(("target_oracle", st["oracle"]["steps"], "Upper bound · every real label"))
    return out


_STEP = re.compile(r"^\s+\[(?P<k>[^\]]+)\]\s+(?P<s>\d+)/(?P<t>\d+)\s.*\((?P<sec>\d+)s\)")
_START = re.compile(r"^\[(?P<k>[^\]]+)\] (?P<what>training|loaded checkpoint)")


def progress(cfg: Dict, log: str, running: bool) -> Dict:
    """Parse a pipeline job log into overall progress, per-stage state and status."""
    stages = plan(cfg)
    keys = [k for k, _, _ in stages]
    done, cur, cur_step, loaded = set(), None, 0, set()
    for line in log.splitlines():
        m = _START.match(line)
        if m and m["k"] in keys:
            if cur and cur != m["k"]:
                done.add(cur)
            cur, cur_step = m["k"], 0
            if m["what"] == "loaded checkpoint":
                loaded.add(cur)
                done.add(cur)
            continue
        m = _STEP.match(line)
        if m and m["k"] in keys:
            cur, cur_step = m["k"], int(m["s"])
            if int(m["s"]) >= int(m["t"]):
                done.add(cur)
    finished = "done in " in log
    if finished:
        done = set(keys)
    total = sum(s for _, s, _ in stages)
    completed = sum(s for k, s, _ in stages if k in done)
    if cur and cur not in done:
        completed += cur_step
    status = ("finished" if finished else
              "waiting_labels" if "annotation queries" in log or "still unlabelled" in log else
              "error" if "Traceback" in log else
              "running" if running else "stopped")
    rows = []
    for k, s, title in stages:
        state = "done" if k in done else ("active" if k == cur and running else "pending")
        rows.append({"key": k, "steps": s, "title": title, "state": state, "loaded": k in loaded,
                     "step": s if k in done else (cur_step if k == cur else 0)})
    return {"frac": completed / max(total, 1), "stages": rows, "status": status, "current": cur}


# ----------------------------------------------------------------- results
def list_runs() -> List[str]:
    if not RUNS.is_dir():
        return []
    runs = [d for d in RUNS.iterdir() if d.is_dir() and (d / "results.json").exists() and not d.name.startswith("_")]
    return [d.name for d in sorted(runs, key=lambda d: (d / "results.json").stat().st_mtime, reverse=True)]


def load_results(run: str) -> Dict:
    with open(RUNS / run / "results.json", encoding="utf-8") as f:
        return json.load(f)


def method_rows(res: Dict) -> List[Dict]:
    rows = []
    for k, v in res["results"].items():
        if k.startswith("_"):
            continue
        group = ("zero" if v["n_target_labels"] == 0 else
                 "oracle" if k == "target_oracle" else
                 "baseline" if k.startswith(("target_fewshot", "source_finetune")) else "active")
        rows.append({"key": k, "group": group, "label": pretty(k), **v})
    return rows


def pretty(k: str) -> str:
    names = {"source_only": "Synthetic only", "source_only+adabn": "+ AdaBN (target BN stats)",
             "dr_fda+adabn": "+ Domain rand. + Fourier DA", "dr_fda_align+adabn": "+ CDAN / CORAL alignment",
             "uda_full": "+ Mean-teacher self-training", "target_oracle": "All real labels (oracle)"}
    if k in names:
        return names[k]
    m = re.match(r"active_(\w+?)_(\d+)lbl", k)
    if m:
        return f"Active · {m[1]} · {m[2]} labels"
    m = re.match(r"target_fewshot_(\d+)lbl", k)
    if m:
        return f"Real labels only · {m[1]}"
    m = re.match(r"source_finetune_(\d+)lbl", k)
    if m:
        return f"Fine-tune synthetic model · {m[1]}"
    return k


def headline(res: Dict) -> Dict:
    """The numbers a judge remembers."""
    r = {k: v for k, v in res["results"].items() if not k.startswith("_")}
    out: Dict = {}
    if "source_only" in r:
        out["source"] = r["source_only"]["acc"]
    zero = [v["acc"] for v in r.values() if v["n_target_labels"] == 0]
    if zero:
        out["zero_label"] = max(zero)
    act = [(v["acc"], v["n_target_labels"], k) for k, v in r.items() if k.startswith("active_")]
    if act:
        main = res["config"].get("active", {}).get("strategy", "hybrid")
        mine = [a for a in act if a[2].startswith(f"active_{main}_")] or act
        best = max(mine, key=lambda a: (a[1], a[0]))  # final round of the main strategy
        out["active"], out["active_labels"] = best[0], best[1]
    if "target_oracle" in r:
        out["oracle"], out["oracle_labels"] = r["target_oracle"]["acc"], r["target_oracle"]["n_target_labels"]
        if "active" in out and out["oracle"] > 0:
            out["oracle_ratio"] = out["active"] / out["oracle"]
            out["label_saving"] = 1 - out["active_labels"] / max(out["oracle_labels"], 1)
    return out


def checkpoint_choices(run: str) -> Dict[str, str]:
    """Friendly name -> checkpoint path, for the models a user would want to try."""
    ck = RUNS / run / "checkpoints"
    if not ck.is_dir():
        return {}
    out = {}
    if (ck / "source_only.pt").exists():
        out["Synthetic only (no adaptation)"] = str(ck / "source_only.pt")
    if (ck / "uda_full.pt").exists():
        out["Adapted · 0 real labels (UDA)"] = str(ck / "uda_full.pt")
    act = sorted(ck.glob("active_*_r*.pt"), key=lambda p: (p.stem.split("_")[1] != "hybrid",
                                                            -int(p.stem.rsplit("r", 1)[1])))
    for p in act:
        lab = p.with_suffix(".pt.labels.json")
        n = len(json.loads(lab.read_text())) if lab.exists() else "?"
        out[f"Adapted + active · {p.stem.split('_')[1]} · {n} labels"] = str(p)
    if (ck / "target_oracle.pt").exists():
        out["Oracle · every real label"] = str(ck / "target_oracle.pt")
    return out


def best_checkpoint_name(choices: Dict[str, str]) -> Optional[str]:
    for name in choices:
        if name.startswith("Adapted + active · hybrid"):
            return name
    for name in choices:
        if name.startswith("Adapted"):
            return name
    return next(iter(choices), None)


# --------------------------------------------------------------- inference
def load_model(cfg: Dict, ckpt: str):
    import torch
    from sim2real.models import Sim2RealNet
    m = cfg["model"]
    model = Sim2RealNet(len(cfg["data"]["classes"]), m.get("backbone", "small_resnet"), False,
                        m.get("bottleneck_dim", 256), m.get("dropout", 0.2))
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd["teacher"] if sd.get("teacher") is not None else sd["model"])
    return model.eval()


def to_tensor(img, size: int):
    import torch
    from PIL import Image
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255)[None]


def classify(model, img, size: int, with_cam: bool = True):
    """Returns (probs np.ndarray[C], cam np.ndarray[H,W] or None)."""
    import torch
    x = to_tensor(img, size)
    if not with_cam:
        with torch.no_grad():
            return model(x).softmax(1)[0].numpy(), None
    from sim2real.explain import GradCAM
    g = GradCAM(model)
    try:
        cam, probs = g(x)
    finally:
        g.remove()
    return probs[0].numpy(), cam[0].numpy()


def cam_overlay(img, cam: np.ndarray, out_size: int = 320, alpha: float = 0.45):
    from matplotlib import colormaps
    from PIL import Image
    base = img.convert("RGB").resize((out_size, out_size), Image.BILINEAR)
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize((out_size, out_size), Image.BILINEAR)
    rgba = colormaps["inferno"](np.asarray(heat) / 255.0)[..., :3]
    blend = (1 - alpha) * np.asarray(base) / 255.0 + alpha * rgba
    return Image.fromarray((blend.clip(0, 1) * 255).astype(np.uint8))


# ------------------------------------------------------- human annotation
def pending_queries(run: str) -> Tuple[Optional[Path], List[Dict]]:
    """The first annotation CSV with unlabelled rows, and its rows."""
    d = RUNS / run / "annotations"
    if not d.is_dir():
        return None, []
    for p in sorted(d.glob("queries_round*.csv"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])):
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if any(not r["label"].strip() for r in rows):
            return p, rows
    return None, []


def save_labels(path: Path, rows: List[Dict], labels: Dict[str, str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "path", "label"])
        for r in rows:
            w.writerow([r["index"], r["path"], labels.get(r["index"], r["label"]).strip()])


def annotation_history(run: str) -> List[Dict]:
    d = RUNS / run / "annotations"
    out = []
    for p in sorted(d.glob("queries_round*.csv")) if d.is_dir() else []:
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        truth = [Path(r["path"]).parent.name for r in rows]
        lab = [r["label"].strip() for r in rows]
        n = sum(bool(l) for l in lab)
        agree = sum(l == t for l, t in zip(lab, truth) if l)
        out.append({"round": int(re.findall(r"\d+", p.stem)[0]), "queried": len(rows), "labelled": n,
                    "agree": agree})
    return out
