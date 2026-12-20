"""
test_training.py - check the trained model live on the OAK-1 PoE
================================================================
Only model testing: live view, part detection, part count, OK / NOT OK on screen.
No lamp, no printer, no batch. Autofocus is OFF - focus is fixed and saved.

Every variant in recipes/ is tested with ITS OWN model:
    KIT_B -> models/KIT_B_best.pt      KIT_A -> models/KIT_A_best.pt
Both models are loaded at start. AUTO (default) finds the variant from the image, exactly
like the station (config.json "variant_detection"); keys 1 = KIT_A, 2 = KIT_B fix one variant.

Run (from the KitInspection folder):
    python test_training.py                        (AUTO: KIT_B / KIT_A found from the image)
    python test_training.py --variant KIT_A          (only KIT_A)
    python test_training.py --ip 127.0.0.1 --variant KIT_B
    python test_training.py --variant KIT_A --model models/other.pt   (try another KIT_A model)

Keys
    a        AUTO on / off (find KIT_B / KIT_A from the image)
    1 / 2    fixed variant: 1 = KIT_A, 2 = KIT_B (alphabetical) - model + part list change together
    v        next variant
    q        quit (prints the summary per variant)
    SPACE    pause / resume
    s        save frame: raw + annotated + YOLO label (for retraining)
    + / -    confidence up / down
    , / .    focus nearer / farther (5 steps)      [ / ]  focus 1 step
    f        one-shot autofocus, then LOCK at that position (use once at setup)
    l        lock / unlock exposure and white balance
    p        print every detection with its confidence (find the false grommet score)
    g / h    grommet threshold up / down by 0.05
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
FOCUS_FILE = ROOT / "camera_focus.json"

ACTIVE = {"name": ""}   # selected variant
RECIPE = {}             # part -> quantity of the selected variant (recipes/<variant>.json)
CLASS_MAP = {}          # model class name -> recipe name, from the recipe's "model" block

# Stricter confidence for parts that look like an empty pocket.
# Press 'p' with a box in view to see the real scores, then set this between the
# false grommet's score and the real grommets' scores (keys g / h).
# Taken from the recipe's "model": {"class_conf": {...}}; KIT_B keeps its old 0.70 default.
CLASS_CONF = {}

GREEN, RED, AMBER, WHITE = (0, 170, 0), (0, 0, 220), (0, 165, 255), (255, 255, 255)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# =============================================================== camera
class Camera:
    def __init__(self, ip, focus, w=1920, h=1080, fps=15):
        import depthai as dai
        self.dai = dai
        self.v3 = int(dai.__version__.split(".")[0]) >= 3
        self.focus = focus
        self.locked = False
        info = dai.DeviceInfo(ip) if ip else None
        log(f"depthai {dai.__version__} - connecting to {ip or 'first camera found'} ...")

        if self.v3:
            self.device = dai.Device(info) if info else dai.Device()
            log("device found, building pipeline")
            self.pipeline = dai.Pipeline(self.device)
            cam = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            try:
                cam.initialControl.setManualFocus(int(focus))   # focus fixed from the first frame
            except Exception:
                pass
            out = cam.requestOutput((w, h), type=dai.ImgFrame.Type.BGR888p, fps=fps)
            self.q = out.createOutputQueue(maxSize=4, blocking=False)
            self.ctrl_q = cam.inputControl.createInputQueue()
            self.pipeline.start()
        else:
            p = dai.Pipeline()
            cam = p.create(dai.node.ColorCamera)
            cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
            cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
            cam.setInterleaved(False)
            cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
            cam.setPreviewSize(w, h)
            cam.setFps(fps)
            cam.initialControl.setManualFocus(int(focus))
            xo = p.create(dai.node.XLinkOut)
            xo.setStreamName("rgb")
            xo.input.setBlocking(False)
            xo.input.setQueueSize(2)
            cam.preview.link(xo.input)
            xi = p.create(dai.node.XLinkIn)
            xi.setStreamName("ctrl")
            xi.out.link(cam.inputControl)
            self.device = dai.Device(p, info) if info else dai.Device(p)
            self.q = self.device.getOutputQueue("rgb", 4, False)
            self.ctrl_q = self.device.getInputQueue("ctrl")
        log("camera started")
        time.sleep(0.5)
        self.set_focus(focus)

    def _send(self, c):
        try:
            self.ctrl_q.send(c)
        except Exception as e:
            log(f"control not sent: {e}")

    def set_focus(self, value):
        self.focus = int(max(0, min(255, value)))
        c = self.dai.CameraControl()
        try:
            c.setAutoFocusMode(self.dai.CameraControl.AutoFocusMode.OFF)
        except Exception:
            pass
        c.setManualFocus(self.focus)
        self._send(c)

    def autofocus_once(self, seconds=2.5):
        """Let the camera focus once, read where the lens ended up, then lock it there."""
        c = self.dai.CameraControl()
        c.setAutoFocusMode(self.dai.CameraControl.AutoFocusMode.AUTO)
        c.setAutoFocusTrigger()
        self._send(c)
        lens, t0 = None, time.time()
        while time.time() - t0 < seconds:
            msg = self.q.tryGet()
            if msg is not None:
                try:
                    lens = msg.getLensPosition()
                except Exception:
                    pass
            time.sleep(0.01)
        if lens is not None and lens > 0:
            self.set_focus(lens)
        else:
            self.set_focus(self.focus)
        return self.focus

    def lock_exposure(self, lock):
        c = self.dai.CameraControl()
        if lock:
            c.setAutoExposureLock(True)
            c.setAutoWhiteBalanceLock(True)
        else:
            c.setAutoExposureLock(False)
            c.setAutoWhiteBalanceLock(False)
            c.setAutoExposureEnable()
        self._send(c)
        self.locked = lock

    def read(self, timeout=5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            msg = self.q.tryGet()
            if msg is not None:
                return msg.getCvFrame()
            time.sleep(0.003)
        return None

    def close(self):
        try:
            if self.v3:
                self.pipeline.stop()
            self.device.close()
        except Exception:
            pass


# =============================================================== detection
def detect(model, frame, imgsz, conf, device):
    """Stretch to a square exactly like the Roboflow export, then map boxes back."""
    h, w = frame.shape[:2]
    inp = cv2.resize(frame, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    low = min([conf] + [v for v in CLASS_CONF.values() if v > 0])   # per-part value may be lower
    r = model.predict(inp, imgsz=imgsz, conf=low, iou=0.5, device=device, verbose=False)[0]
    out = []
    if r.boxes is not None and len(r.boxes):
        sx, sy = w / imgsz, h / imgsz
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                          r.boxes.conf.cpu().numpy()):
            name = model.names[int(c)]
            name = CLASS_MAP.get(name, name)
            if s < CLASS_CONF.get(name, conf):
                continue
            out.append((name, float(s), x1 * sx, y1 * sy, x2 * sx, y2 * sy))
    return out


def check(dets):
    counts = Counter(d[0] for d in dets)
    problems = []
    for name, need in RECIPE.items():
        got = counts.get(name, 0)
        if got != need:
            problems.append(f"{name} {got}/{need} {'MISSING' if got < need else 'EXTRA'}")
    return counts, problems


def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


# =============================================================== drawing
COLORS = [(255, 120, 40), (40, 200, 255), (60, 220, 60), (200, 200, 200),
          (255, 60, 200), (0, 160, 255), (120, 80, 255), (0, 255, 200)]


def draw(frame, dets, counts, problems, info):
    img = frame.copy()
    names = list(RECIPE)
    for name, s, x1, y1, x2, y2 in dets:
        col = COLORS[names.index(name) % len(COLORS)] if name in names else WHITE
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(img, f"{name} {s:.2f}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

    h, w = img.shape[:2]
    ok = not problems
    cv2.rectangle(img, (0, 0), (w, 70), GREEN if ok else RED, -1)
    title = f"{ACTIVE['name']}  {'OK' if ok else 'NOT OK'}"
    cv2.putText(img, title, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.7, WHITE, 4)
    tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.7, 4)[0][0]
    cv2.putText(img, info, (tw + 60, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)

    ov = img.copy()
    cv2.rectangle(ov, (10, 85), (420, 95 + 30 * len(RECIPE)), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
    y = 110
    for name, need in RECIPE.items():
        got = counts.get(name, 0)
        cv2.putText(img, f"{name:<16} {got}/{need}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 220, 0) if got == need else (0, 0, 255), 2)
        y += 30
    return img


def save(frame, annotated, dets, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    cv2.imwrite(str(out_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out_dir / f"{stem}_det.jpg"), annotated)
    h, w = frame.shape[:2]
    names = list(RECIPE)
    with open(out_dir / f"{stem}.txt", "w") as f:
        for name, _, x1, y1, x2, y2 in dets:
            f.write(f"{name}\t{(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                    f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
    return stem


# =============================================================== variants
class Variant:
    """One box type: its recipe, its own model and its own thresholds + test statistics."""

    def __init__(self, name, recipe, ms, model, conf):
        self.name, self.recipe, self.model, self.conf = name, recipe, model, conf
        self.expected = dict(recipe["expected"])
        self.class_map = dict(ms["class_map"])
        self.class_conf = dict(ms["class_conf"])
        # KIT_B keeps its old grommet threshold; per-part values set in the station are used too
        if name == "KIT_B":
            self.class_conf.setdefault("RUBBER GROMMET", 0.70)
        self.imgsz = ms["imgsz"]
        self.frames = self.ok_frames = 0
        self.seen, self.conf_sum, self.boxes = Counter(), Counter(), Counter()


def activate(v):
    """Point the module-level tables at variant v (used by detect / check / draw / save)."""
    ACTIVE["name"] = v.name
    RECIPE.clear()
    RECIPE.update(v.expected)
    CLASS_MAP.clear()
    CLASS_MAP.update(v.class_map)
    CLASS_CONF.clear()
    CLASS_CONF.update(v.class_conf)


def load_variants(args, device):
    from ultralytics import YOLO
    from core.config import list_recipes, load_config, model_settings

    cfg = load_config()
    recipes = list_recipes(only_enabled=True)
    if args.variant and args.variant not in recipes:
        sys.exit(f"Unknown or disabled variant {args.variant}. Recipes: {list(recipes)}")
    variants, cache = [], {}
    for name, recipe in recipes.items():
        ms = model_settings(cfg, recipe)
        path = ms["path"]
        if args.model and name == args.variant:
            path = Path(args.model) if Path(args.model).is_absolute() else ROOT / args.model
        if not Path(path).exists():
            log(f"WARNING: {name} skipped - model not found: {path}")
            continue
        if str(path) not in cache:
            log(f"loading {name} model {Path(path).name} ...")
            m = YOLO(str(path))
            m.predict(np.zeros((ms["imgsz"], ms["imgsz"], 3), np.uint8), imgsz=ms["imgsz"],
                      device=device, verbose=False)
            cache[str(path)] = m
        model = cache[str(path)]
        v = Variant(name, recipe, ms, model, args.conf if args.conf is not None else ms["conf"])
        names = [v.class_map.get(n, n) for n in model.names.values()]
        unknown = [c for c in v.expected if c not in names]
        if unknown:
            log(f"WARNING: {name} model does not have classes {unknown}. Model classes: {names}")
        log(f"  {name}: {Path(path).name}  parts {sum(v.expected.values())}  {list(v.expected)}")
        variants.append(v)
    if not variants:
        sys.exit("No model could be loaded - check the model paths in recipes/*.json")
    return variants


def choose_start(variants, wanted):
    if wanted:
        return next(i for i, v in enumerate(variants) if v.name == wanted)
    return 0


def auto_settings(variants):
    """Order + insert thresholds for AUTO, from config.json "variant_detection"."""
    from core.config import load_config
    vd = {"order": ["KIT_B", "KIT_A"], "anchor_conf": {"KIT_B": 0.35, "KIT_A": 0.5}}
    vd.update(load_config().get("variant_detection") or {})
    by_name = {v.name: v for v in variants}
    order = [by_name[n] for n in vd["order"] if n in by_name]
    order += [v for v in variants if v not in order]
    return order, vd["anchor_conf"]


def auto_detect(order, thr, frame, device):
    """Ask the models in order; the first that finds ITS OWN insert decides.
    Returns (variant or None, detections, {variant: insert score})."""
    scores, dets = {}, []
    for x in order:
        activate(x)
        dets = detect(x.model, frame, x.imgsz, x.conf, device)
        anchor = x.recipe.get("anchor_class")
        sc = max([d[1] for d in dets if d[0] == anchor] or [0.0])
        scores[x.name] = sc
        if sc >= thr.get(x.name, 0.5):
            return x, dets, scores
    return None, dets, scores


def print_summary(v):
    if not v.frames:
        return
    print("\n" + "=" * 78)
    print(f" {v.name}: {v.frames} frames tested   OK in {v.ok_frames} ({100 * v.ok_frames / v.frames:.1f}%)")
    print("-" * 78)
    print(f" {'PART':<18}{'SEEN IN FRAMES':>16}{'AVG BOXES':>11}{'NEED':>6}{'AVG CONF':>10}  NOTE")
    for name, need in v.expected.items():
        avg_boxes = v.boxes[name] / v.frames
        avg_conf = v.conf_sum[name] / v.boxes[name] if v.boxes[name] else 0
        note = ("never found" if not v.boxes[name] else
                "weak - add images" if avg_conf < 0.6 else
                "count wrong" if abs(avg_boxes - need) > 0.3 else "good")
        print(f" {name:<18}{100 * v.seen[name] / v.frames:>15.1f}%{avg_boxes:>11.2f}{need:>6}{avg_conf:>10.2f}  {note}")
    print("=" * 78)


# =============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default=None)
    ap.add_argument("--variant", default=None, help="KIT_B or KIT_A to start with (default: ask)")
    ap.add_argument("--model", default=None, help="override the model of --variant")
    ap.add_argument("--conf", type=float, default=None, help="default: from config / recipe")
    ap.add_argument("--focus", type=int, default=None, help="0-255, overrides the saved value")
    args = ap.parse_args()
    if args.model and not args.variant:
        sys.exit("--model needs --variant (which variant the model is for)")

    sys.path.insert(0, str(ROOT))
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    log(f"device: {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")
    variants = load_variants(args, device)
    vi = choose_start(variants, args.variant)
    v = variants[vi]
    activate(v)
    auto = args.variant is None and len(variants) > 1
    auto_order, auto_thr = auto_settings(variants)
    scores = {}
    log(("AUTO - KIT_B / KIT_A found from the image" if auto else f"testing {v.name}") +
        "  (keys: a=AUTO, " + ", ".join(f"{i + 1}={x.name}" for i, x in enumerate(variants)) + ")")

    focus = args.focus
    if focus is None:
        try:
            focus = json.loads(FOCUS_FILE.read_text())["focus"]
        except Exception:
            focus = 130
    log(f"focus (fixed, autofocus OFF): {focus}")

    cam = Camera(args.ip, focus)
    out_root = ROOT / "test_results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    paused = False
    fps, t_prev = 0.0, time.time()
    frame = annotated = None
    dets = []

    win = "Model test - q quit, a AUTO, 1/2 variant, s save, f autofocus+lock, , . focus, +/- conf"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    try:
        while True:
            if not paused:
                f = cam.read()
                if f is None:
                    log("no frame for 5 s - camera stream lost")
                    break
                frame = f
                if auto:
                    hit, dets, scores = auto_detect(auto_order, auto_thr, frame, device)
                    if hit is not None and hit is not v:
                        log(f"AUTO: {hit.name} box")
                    if hit is not None:
                        v, vi = hit, variants.index(hit)
                    activate(v)
                    if hit is None:
                        dets = detect(v.model, frame, v.imgsz, v.conf, device)
                else:
                    dets = detect(v.model, frame, v.imgsz, v.conf, device)
                counts, problems = check(dets)
                if auto and not any(d[0] == v.recipe.get("anchor_class") for d in dets):
                    ACTIVE["name"] = "AUTO: no box"
                elif auto:
                    ACTIVE["name"] = f"AUTO:{v.name}"

                if ACTIVE["name"] != "AUTO: no box":         # empty frames do not count
                    v.frames += 1
                    v.ok_frames += not problems
                    for n in set(d[0] for d in dets):
                        v.seen[n] += 1
                    for d in dets:
                        v.boxes[d[0]] += 1
                        v.conf_sum[d[0]] += d[1]

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now
                sc_txt = ("  " + " ".join(f"{k} {x:.2f}" for k, x in scores.items())) if auto else ""
                info = (f"{fps:4.1f} fps{sc_txt}  conf {v.conf:.2f}  grommet {CLASS_CONF.get('RUBBER GROMMET', v.conf):.2f}  "
                        f"focus {cam.focus}  sharp {sharpness(frame):4.0f}  exp {'LOCK' if cam.locked else 'auto'}")
                annotated = draw(frame, dets, counts, problems, info)

            cv2.imshow(win, annotated if annotated is not None else np.zeros((720, 1280, 3), np.uint8))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("a") and len(variants) > 1:
                auto = not auto
                log("AUTO on - KIT_B / KIT_A found from the image" if auto else f"AUTO off - fixed {v.name}")
            elif ord("1") <= k <= ord("9") or k == ord("v"):
                ni = (vi + 1) % len(variants) if k == ord("v") else k - ord("1")
                if ni < len(variants) and (ni != vi or auto):
                    auto = False
                    vi, v = ni, variants[ni]
                    activate(v)
                    annotated = None
                    log(f"fixed variant {v.name} (AUTO off) - model + part list changed")
            elif k == 32:
                paused = not paused
            elif k == ord("s") and frame is not None:
                log(f"saved {save(frame, annotated, dets, out_root / v.name)}")
            elif k in (ord("+"), ord("=")):
                v.conf = round(min(0.95, v.conf + 0.05), 2)
            elif k == ord("-"):
                v.conf = round(max(0.05, v.conf - 0.05), 2)
            elif k in (ord(","), ord(".")) or k in (ord("["), ord("]")):
                step = 5 if k in (ord(","), ord(".")) else 1
                cam.set_focus(cam.focus + (step if k in (ord("."), ord("]")) else -step))
                FOCUS_FILE.write_text(json.dumps({"focus": cam.focus}))
            elif k == ord("f"):
                log("autofocus once ...")
                pos = cam.autofocus_once()
                FOCUS_FILE.write_text(json.dumps({"focus": pos}))
                log(f"focus locked at {pos} (saved, used next time)")
            elif k == ord("p"):
                print(f"\n--- {v.name} detections (class, confidence, centre x,y) ---")
                for name, sc, x1, y1, x2, y2 in sorted(dets, key=lambda d: (d[0], d[3], d[2])):
                    print(f"   {name:<18} {sc:.2f}   at ({(x1 + x2) / 2:5.0f}, {(y1 + y2) / 2:5.0f})")
                print(f"   grommet threshold now {CLASS_CONF.get('RUBBER GROMMET', v.conf):.2f}\n")
            elif k in (ord("g"), ord("h")):
                val = CLASS_CONF.get("RUBBER GROMMET", v.conf) + (0.05 if k == ord("g") else -0.05)
                CLASS_CONF["RUBBER GROMMET"] = round(min(0.95, max(0.05, val)), 2)
                v.class_conf["RUBBER GROMMET"] = CLASS_CONF["RUBBER GROMMET"]   # keep it for this variant
                log(f"{v.name} grommet threshold {CLASS_CONF['RUBBER GROMMET']:.2f}")
            elif k == ord("l"):
                cam.lock_exposure(not cam.locked)
                log(f"exposure {'LOCKED' if cam.locked else 'auto'}")
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        cv2.destroyAllWindows()

    for x in variants:
        print_summary(x)
    print(" Point the camera at a COMPLETE box: OK% should be close to 100.")
    print(" Remove one part: it must turn NOT OK every time.\n")


if __name__ == "__main__":
    main()