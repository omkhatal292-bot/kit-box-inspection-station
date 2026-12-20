"""
KIT_B kit box - YOLO training
---------------------------
Trains a part-detection model on your annotated KIT_B dataset. Every part class
is detected and counted; a box is NOT OK when any class count falls short of
the recipe, so the model itself only has to find parts reliably.

Install once:
    pip install ultralytics

Run:
    python train.py                         auto settings
    python train.py --data dataset
    python train.py --model yolo11s.pt --imgsz 960 --epochs 150
    python train.py --check                 inspect the dataset, train nothing

Model choice (automatic unless you pass --model)
    GPU present -> yolo11s.pt at 960 px   (best accuracy for small parts)
    CPU only    -> yolo11n.pt at 640 px   (trains in a sensible time)

Outputs
    weights/best.pt              the trained model
    recipe_kit_b.json              part quantities, built from the dataset itself
    runs/kit_b/                    curves, confusion matrix, validation images
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.resolve()


# --------------------------------------------------------------- dataset

def find_data_yaml(given):
    if given:
        p = Path(given)
        if p.is_file():
            return p
        if (p / "data.yaml").is_file():
            return p / "data.yaml"
        sys.exit(f"No data.yaml found at {given}")
    for cand in [ROOT / "dataset" / "data.yaml", ROOT / "data.yaml"]:
        if cand.is_file():
            return cand
    hits = list(ROOT.glob("*/data.yaml")) + list(ROOT.glob("*/*/data.yaml"))
    if hits:
        return hits[0]
    sys.exit("data.yaml not found. Pass it with --data")


def absolutise(yaml_path):
    """Rewrite data.yaml with absolute paths so training works from any folder."""
    import yaml
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    base = yaml_path.parent
    cfg["path"] = str(base)
    for split, default in (("train", "train/images"), ("val", "valid/images")):
        rel = cfg.get(split, default)
        rel = str(rel).replace("../", "").lstrip("./")
        if not (base / rel).exists():
            for alt in (default, default.replace("valid", "val")):
                if (base / alt).exists():
                    rel = alt
                    break
        cfg[split] = rel
    for alt in ("test/images",):
        if (base / alt).exists():
            cfg["test"] = alt

    out = ROOT / "data_abs.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out, cfg


def inspect(cfg, yaml_path):
    """Count images and instances per class, and flag common dataset problems."""
    base = yaml_path.parent
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]

    report = {}
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = base / rel
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        if not img_dir.exists():
            continue
        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        counter, empty = Counter(), 0
        for lbl in lbl_dir.glob("*.txt"):
            lines = [l for l in lbl.read_text().splitlines() if l.strip()]
            if not lines:
                empty += 1
            for l in lines:
                counter[int(l.split()[0])] += 1
        report[split] = {"images": len(imgs), "counts": counter, "empty": empty}

    print("\n" + "=" * 62)
    print("DATASET")
    print("=" * 62)
    for split, r in report.items():
        print(f"{split:6s} {r['images']:4d} images   "
              f"{sum(r['counts'].values()):5d} boxes   {r['empty']} empty labels")
    print(f"\n{'class':<28}{'train':>8}{'val':>8}{'per image':>12}")
    print("-" * 62)
    tr = report.get("train", {"counts": Counter(), "images": 1})
    va = report.get("val", {"counts": Counter()})
    per_img = {}
    for i, n in enumerate(names):
        t, v = tr["counts"].get(i, 0), va["counts"].get(i, 0)
        pi = t / max(tr["images"], 1)
        per_img[n] = pi
        print(f"{n:<28}{t:>8}{v:>8}{pi:>12.2f}")

    warn = []
    if tr["images"] < 150:
        warn.append(f"only {tr['images']} training images - 250+ is much safer")
    for i, n in enumerate(names):
        if tr["counts"].get(i, 0) == 0:
            warn.append(f"class '{n}' has no training boxes at all")
        elif va["counts"].get(i, 0) == 0:
            warn.append(f"class '{n}' never appears in validation")
    if report.get("val", {}).get("images", 0) < 25:
        warn.append("fewer than 25 validation images - the scores will not be meaningful")
    if warn:
        print("\nWARNINGS")
        for w in warn:
            print("  !", w)
    print()
    return names, per_img


def write_recipe(names, per_img):
    """Expected quantity per class, rounded from the average seen in training."""
    expected = {n: max(1, round(per_img.get(n, 1))) for n in names}
    recipe = {
        "box_type": "KIT_B",
        "note": "Quantities were derived from the dataset. CHECK THEM against a real box.",
        "expected": expected,
        "coating_classes": [],
    }
    out = ROOT / "runs" / "recipe_from_dataset.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(recipe, f, indent=2)
    print(f"Recipe written to {out.name}: {expected}\n")


# --------------------------------------------------------------- training

def pick_setup(model_arg, imgsz_arg, batch_arg):
    import torch
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        # 640 matches the Roboflow export size; 960 only helps if images are exported >= 960
        dev, model, imgsz, batch = 0, "yolo11s.pt", 640, (8 if vram >= 6 else 4)
        print(f"[INFO] GPU found: {torch.cuda.get_device_name(0)} ({vram:.1f} GB)")
    else:
        dev, model, imgsz, batch = "cpu", "yolo11n.pt", 640, 4
        print("[INFO] No GPU - training on CPU with the small model")
    return (dev,
            model_arg or model,
            imgsz_arg or imgsz,
            batch_arg or batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="dataset folder or data.yaml")
    ap.add_argument("--model", help="yolo11n.pt | yolo11s.pt | yolov8n.pt | yolov8s.pt")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--name", default="kit_b")
    ap.add_argument("--check", action="store_true", help="inspect the dataset only")
    args = ap.parse_args()

    yaml_path = find_data_yaml(args.data)
    data_abs, cfg = absolutise(yaml_path)
    names, per_img = inspect(cfg, yaml_path)
    write_recipe(names, per_img)
    if args.check:
        return

    dev, model_name, imgsz, batch = pick_setup(args.model, args.imgsz, args.batch)
    local = ROOT / "models" / model_name
    weights = str(local) if local.exists() else model_name

    print(f"[INFO] model {model_name}   imgsz {imgsz}   batch {batch}   "
          f"epochs {args.epochs}\n")

    from ultralytics import YOLO
    model = YOLO(weights)

    model.train(
        data=str(data_abs),
        epochs=args.epochs,
        imgsz=imgsz,
        batch=batch,
        device=dev,
        workers=0,
        patience=args.patience,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        cache="ram",
        plots=True,
        # the box always sits the same way under fixed light, so keep
        # augmentation small and geometric only
        degrees=4.0,
        translate=0.06,
        scale=0.25,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.0,
        hsv_h=0.010,
        hsv_s=0.25,
        hsv_v=0.25,
    )

    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if not best.exists():
        sys.exit("Training ended but best.pt is missing - check the log above.")
    (ROOT / "weights").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "weights" / "best.pt")
    print(f"[INFO] New model: weights/best.pt  -> test it, then copy it to models/<VARIANT>_best.pt (e.g. models/KIT_A_best.pt) for the station")

    print("\n[INFO] validating best weights")
    trained = YOLO(str(best))
    m = trained.val(data=str(data_abs), device=dev, workers=0, split="val",
                    project=str(ROOT / "runs"), name=f"{args.name}_val", exist_ok=True)

    print("\n" + "=" * 62)
    print(f"  mAP50     {m.box.map50:.3f}")
    print(f"  mAP50-95  {m.box.map:.3f}")
    print(f"  precision {m.box.mp:.3f}")
    print(f"  recall    {m.box.mr:.3f}")
    print("-" * 62)
    try:
        for i, c in enumerate(m.box.ap_class_index):
            print(f"  {trained.names[int(c)]:<26} "
                  f"P {m.box.p[i]:.3f}  R {m.box.r[i]:.3f}  mAP50 {m.box.ap50[i]:.3f}")
    except Exception:
        pass
    print("=" * 62)
    print("\nAny class with recall below about 0.95 is where a missing part will")
    print("slip through. Add images of that part before going to the line.\n")
    print(f"  weights : {ROOT / 'weights' / 'best.pt'}")
    print(f"  plots   : {ROOT / 'runs' / args.name}")
    print("  next    : python oak_live.py\n")


if __name__ == "__main__":
    main()