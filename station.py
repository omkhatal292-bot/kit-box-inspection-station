"""
Kit Box Inspection Station - fully automatic operator dashboard
===================================================================
No buttons in normal work. Both models (KIT_A_best.pt and KIT_B_best.pt) run on EVERY camera
frame at the same time and the station finds out by itself which box is under the camera.

Operator flow (nothing to click)
  1. Start the program. It starts working as soon as the models are loaded.
  2. Put a box under the camera            -> "BOX DETECTED - hold still"
  3. The box lies still (its parts stay the same for ~0.5 s) -> it is checked (both models, 5 frames)
       OK     -> QR label printed at once (box type, box No., serial), green lamp.
       NOT OK -> NO QR, red lamp, dashboard shows what is missing.
  4. NOT OK box: put the missing part in -> as soon as the box is still again it is checked
     again by itself. It keeps its box number; when it is OK now, its QR is printed.
  5. Take the box away and put the next one -> the next box gets the next number.
  No hand / motion detection: only what the models see in the box is used.

Day-wise records: box numbers start at 1 every day. The dashboard lists today's boxes
(No., time, type, OK / NOT OK, what was missing, QR) and any earlier day can be selected.
Files: data/csv/<date>_boxes.csv (one row per box) and data/csv/<date>.csv (every check).

Safety rules
  - The box type is decided over all vote frames; if the two types are too close to call
    the box is NOT OK ("BOX TYPE UNCERTAIN") and gets no QR.
  - If the label cannot be printed the box is NOT OK (a box never looks OK without a label).
  - One QR per box: checking the same box again does not print a second label.

Engineer mode (password in config.json): camera, focus, confidence, teach pockets, learn box
type fingerprint, automatic check timing, test printer / lamp.

Run:  python station.py            -> web dashboard in the browser (http://localhost:5050)
      python station.py --classic  -> the old desktop window
"""

import os
import queue
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk

from core.box_type import BoxTypeClassifier, learn_signature
from core.camera import CameraError, OakCamera, store_focus
from core.config import DATA_DIR, list_recipes, load_config, model_settings, save_config, save_recipe
from core.detector import ParallelDetectors, detector_from_settings, draw_dets
from core.inspector import SlotTeacher, anchor_of, draw_slots, focus_on_box, inspect, vote
from core.printer import LabelPrinter, PrintError
from core.settings_window import SettingsWindow
from core.storage import Storage, short_problems
from core.tower_lamp import TowerLamp
from core.trigger import EMPTY, INSPECT, RESULT, SETTLING_B, BoxTrigger

GREEN, RED, AMBER, GREY, BLUE = "#1e9e3a", "#d32f2f", "#f0a500", "#5f6b7a", "#1565c0"
DARK, PANEL, CARD, MUTED = "#141a21", "#1b222c", "#232d3a", "#90a4ae"
TYPE_COLORS = ["#2f80ed", "#9b51e0", "#00a3a3", "#f2994a"]     # one colour per box type
TRIGGER_DEFAULTS = {"present_frames": 3, "stable_frames": 10, "absent_frames": 3, "jitter": 0.04,
                    "move_new_box": 0.5}


def ui_font(size, bold=False):
    return ("Segoe UI", size, "bold") if bold else ("Segoe UI", size)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# =============================================================================
# Vision worker - camera, both models, box type, automatic box trigger, decision, QR, lamp, storage
# =============================================================================
class VisionWorker(threading.Thread):
    def __init__(self, cfg, msgs, recipes):
        super().__init__(daemon=True)
        self.cfg, self.msgs, self.recipes = cfg, msgs, recipes
        self.running = True
        self.cam = None
        self.detectors = {}         # box type -> Detector (its own model)
        self.anchor_classes = {}    # box type -> insert class of its model
        self.runner = None          # ParallelDetectors: all models on the same frame
        self.clf = None             # BoxTypeClassifier
        self.box_type = None        # box type under the camera now (None = no box)
        self.locked_type = None     # type fixed for the current check / result
        self.type_info = None       # match % per type (smoothed) for the dashboard
        self._ema = None
        self._last_shown = None
        self.anchor_box = None
        self.frame_lock = threading.Lock()
        self.display = None
        self.last_raw = None

        self.batch = f"B-{datetime.now():%y%m%d}"
        self.batch_active = False   # True = working (set automatically when the models are loaded)
        self.manual_request = False
        self.session = None         # the box on the fixture: box No., tries, QR printed?
        self.teacher = None
        self.learner = None
        self.show_labels = True
        self.final_overlay = None
        self.fps = 0.0
        self.infer_ms = 0.0
        self.sharp = 0.0
        self.af_request = False

        tc = cfg.setdefault("trigger", {})
        for k, v in TRIGGER_DEFAULTS.items():
            tc.setdefault(k, v)
        for old in ("zone", "pixel_threshold", "hand_on_pct", "hand_off_pct", "still_frames",
                    "start_without_hand", "new_box_iou", "auto", "anchor_conf", "motion_threshold"):
            tc.pop(old, None)                         # settings of the old hand / motion trigger
        self.trigger = BoxTrigger(tc)
        self.cur_sig = None                           # what the models see in the box now
        self.cur_anchor = None
        self.cur_err = None
        sel = (cfg.get("variant_detection") or {}).get("select", "AUTO")
        self.fixed_type = sel if sel in recipes else None   # None = AUTO (both models decide)
        self.lamp = TowerLamp(cfg["tower_lamp"])
        self.printer = LabelPrinter(cfg["printer"], DATA_DIR / "labels")
        self.store = Storage(DATA_DIR, cfg["storage"].get("save_images", "all"))
        self._frames = []

    def post(self, kind, **kw):
        self.msgs.put((kind, kw))

    # names used by the Engineer window
    @property
    def variant(self):
        return self.locked_type or self.box_type or next(iter(self.detectors), None)

    @property
    def det(self):
        return self.detectors.get(self.variant)

    # ------------------------------------------------------------------ setup
    def _load_models(self):
        self.post("status", key="model", text="LOADING...", color=AMBER)
        loaded, errors = {}, []
        for name, recipe in self.recipes.items():
            s = model_settings(self.cfg, recipe)
            if not s["path"].exists():
                errors.append(f"{name}: model not found\n{s['path']}")
                continue
            key = (str(s["path"]), s["imgsz"], s["conf"], s["iou"], s["stretch_to_square"],
                   tuple(sorted(s["class_map"].items())), tuple(sorted(s["class_conf"].items())))
            try:
                if key not in loaded:
                    self.post("log", text=f"Loading {name} model {s['path'].name} ...")
                    loaded[key] = detector_from_settings(s)
                self.detectors[name] = loaded[key]
                self.anchor_classes[name] = recipe.get("anchor_class")
            except Exception as e:
                errors.append(f"{name}: {e}")
        if errors:
            self.post("fatal", text="Model problem:\n\n" + "\n\n".join(errors))
        if not self.detectors:
            self.post("status", key="model", text="NO MODEL", color=RED)
            return False
        self.runner = ParallelDetectors(self.detectors)
        vd = self.cfg.setdefault("variant_detection", {})
        self.clf = BoxTypeClassifier({n: self.recipes[n] for n in self.detectors}, self.anchor_classes, vd)
        if len(self.detectors) > 1 and not vd.get("signatures"):
            self.post("log", text="No box type fingerprint yet - Engineer > Tools > Learn box type fingerprint")
        dev = next(iter(self.detectors.values())).device_name
        self.post("status", key="model", text=f"{' + '.join(self.detectors)} | {dev}", color=GREEN)
        self.post("model_loaded", names={n: list(d.names.values()) for n, d in self.detectors.items()})
        return True

    def _connect_camera(self):
        self.post("status", key="camera", text="CONNECTING", color=AMBER)
        try:
            self.cam = OakCamera(self.cfg["camera"])
            self.post("status", key="camera", text="ONLINE", color=GREEN)
            return True
        except CameraError as e:
            self.cam = None
            self.post("status", key="camera", text="OFFLINE", color=RED)
            self.post("log", text=str(e).splitlines()[0])
            return False

    # ------------------------------------------------------------------ box type
    def set_mode(self, select):
        """AUTO (box type found by both models) or a fixed box type chosen by the operator."""
        self.fixed_type = select if select in self.recipes else None
        self._ema = None
        self.locked_type = None
        self.session = None
        self.final_overlay = None
        self.trigger.reset()
        self.box_type = None

    def _update_type(self, info):
        """Smooths the per-frame distances so the shown type does not flicker."""
        if self.fixed_type:                           # operator selected KIT_A or KIT_B
            new = self.fixed_type if info["present"] else None
            self.type_info = dict(info, best=new)
            if self.locked_type is None and new != self.box_type:
                self.box_type = new
                self.post("box_type", name=new)
            return
        if not info["present"]:
            self._ema = None
            new = None
        else:
            a = float(self.cfg.get("variant_detection", {}).get("smoothing", 0.4))
            d = info["dist"]
            self._ema = dict(d) if self._ema is None else {k: (1 - a) * self._ema.get(k, v) + a * v
                                                           for k, v in d.items()}
            s = self.clf.summarise(self._ema, True)
            info = dict(info, match=s["match"], margin=s["margin"], best=s["best"])
            new = s["best"]
        self.type_info = info
        if self.locked_type is None and new != self.box_type:
            self.box_type = new
            self.post("box_type", name=new)

    # ------------------------------------------------------------------ main loop
    def run(self):
        try:
            if not self._load_models():
                return
        except Exception as e:
            self.post("fatal", text=f"Model failed to load:\n{e}")
            return

        t_prev = time.time()
        while self.running:
            if self.cam is None:
                if not self._connect_camera():
                    time.sleep(3)
                    continue
            frame = self.cam.read()
            if frame is None:
                self.post("log", text="Camera stream lost - reconnecting")
                self.cam.close()
                self.cam = None
                self.lamp.busy()
                continue

            self._focus_step(frame)
            t0 = time.time()
            results = self.runner.detect_all(frame, self.cfg.get("roi"))   # KIT_A + KIT_B together
            results = {v: focus_on_box(d, self.anchor_classes.get(v)) for v, d in results.items()}
            self.infer_ms = 0.8 * self.infer_ms + 0.2 * (time.time() - t0) * 1000
            info = self.clf.score(results)
            self._update_type(info)

            cur = (self.type_info or {}).get("best") or self.box_type
            if info["present"] and cur:
                cd = results.get(cur, [])
                ca = anchor_of(cd, self.anchor_classes.get(cur))
                cnt = self.clf.counts(cd)
                self.cur_sig = (cur, tuple(sorted(cnt.items())))
                exp = self.recipes[cur]["expected"]
                self.cur_err = (sum(abs(cnt.get(k, 0) - n) for k, n in exp.items())
                                + sum(v for k, v in cnt.items() if k not in exp))
                self.cur_anchor = (float(ca.x1), float(ca.y1), float(ca.x2), float(ca.y2)) if ca else None
            else:
                self.cur_sig, self.cur_anchor, self.cur_err = None, None, None

            shown = self.locked_type or self.box_type or self._last_shown
            self._last_shown = shown
            dets = results.get(shown, []) if shown else []
            a = anchor_of(dets, self.anchor_classes.get(shown), 0.3) if shown else None
            self.anchor_box = (a.x1, a.y1, a.x2, a.y2) if a else None
            self.last_raw = frame
            view = frame.copy()

            if self.teacher is not None:
                self._teach_step(results.get(self.teacher.recipe["name"], []))
            elif self.learner is not None:
                self._learn_step(results)
            elif self.batch_active:
                self._inspection_step(frame, results, info)
            else:
                self.trigger.update(info["present"], self.cur_sig, self.cur_anchor, self.cur_err)

            if shown:
                draw_dets(view, dets, list(self.detectors[shown].names.values()), self.show_labels)
            if self.final_overlay and self.trigger.state == RESULT:
                draw_slots(view, self.final_overlay)
            self._draw_overlay(view)

            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            with self.frame_lock:
                self.display = view

        self.shutdown()

    def _draw_overlay(self, img):
        h, w = img.shape[:2]
        roi = self.cfg.get("roi")
        if roi:
            cv2.rectangle(img, (int(roi[0] * w), int(roi[1] * h)), (int(roi[2] * w), int(roi[3] * h)),
                          (255, 200, 0), 1)
        t = self.locked_type or self.box_type
        st = self.trigger.state
        extra = ""
        if st == SETTLING_B:
            extra = f"   hold still {min(self.trigger.stable_n, int(self.cfg['trigger']['stable_frames']))}" \
                    f"/{self.cfg['trigger']['stable_frames']}"
        elif st == INSPECT:
            extra = "   CHECKING"
        txt = (f"BOX: {t}" if t else "NO BOX") + extra
        s = max(0.8, w / 1400)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        cv2.rectangle(img, (10, 10), (30 + tw, 30 + th), (30, 30, 30), -1)
        cv2.putText(img, txt, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, s,
                    (0, 200, 255) if extra else ((80, 220, 80) if t else (180, 180, 180)), 2, cv2.LINE_AA)

    def _focus_step(self, frame):
        if self.af_request:
            self.af_request = False
            if self.cam.start_autofocus():
                self.post("log", text="Autofocus running - keep the box still ...")
        pos = self.cam.poll_autofocus()
        if pos is not None:
            self.post("focus_locked", value=pos)
        small = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)
        self.sharp = 0.8 * self.sharp + 0.2 * cv2.Laplacian(small, cv2.CV_64F).var()

    def autofocus(self):
        self.af_request = True

    # ------------------------------------------------------------------ automatic inspection
    def _inspection_step(self, frame, results, info):
        ev = self.trigger.update(info["present"], self.cur_sig, self.cur_anchor, self.cur_err)
        if self.manual_request:                       # "check now" fallback
            self.manual_request = False
            self.trigger.force_inspect()
            ev = "start"

        if ev == "box_in":
            self._frames = []
            self.locked_type = None
            self.final_overlay = None
            self.lamp.busy()
            self.post("box_in", variant=self.box_type)
        elif ev == "start":
            cur = self.fixed_type or (self.type_info or {}).get("best")
            if cur and cur != self.box_type:          # another box type lies there now
                self.box_type = cur
                self.post("box_type", name=cur)
            self._begin_box()
            self._frames = []
            self.locked_type = self.box_type
            self.lamp.busy()
            self.post("inspecting", variant=self.box_type, box_no=self.session["box_no"])
        elif ev == "removed":
            self._rearm()

        if self.trigger.state == INSPECT:
            self._frames.append((results, info["dist"], info["present"]))
            if len(self._frames) >= self.cfg["inspection"].get("frames_to_vote", 5):
                self._decide(frame)

    def _begin_box(self):
        """Same box as before (part added / touched) or a new box -> new box number."""
        s, t = self.session, self.box_type
        if s is None or self.trigger.new_box or (t and s.get("type") and t != s["type"]):
            self.session = {"box_no": self.store.next_box_no(), "attempt": 0, "printed": False,
                            "qr": "", "serial": "", "label": None, "type": t}
        elif t:
            s["type"] = t
        self.trigger.new_box = False

    def _rearm(self):
        self.session = None
        self.final_overlay = None
        self.locked_type = None
        self.lamp.off()
        self.post("ready")

    def _decide(self, frame):
        icfg = self.cfg["inspection"]
        frames, self._frames = self._frames, []
        dec = self.clf.decide([d for _, d, p in frames if p] or [d for _, d, _ in frames])
        auto_best, auto_sure = dec["best"], dec["sure"]
        match_txt = "  ".join(f"{k} {v:.0f}%" for k, v in dec["match"].items())
        if self.fixed_type:                           # operator selected the type: no type decision
            dec = dict(dec, best=self.fixed_type, sure=True)
            match_txt = f"selected {self.fixed_type}  ({match_txt})"
        vt = dec["best"]
        if not any(p for _, _, p in frames) or vt is None:
            vt = None
            final = {"ok": False, "problems": ["NO BOX FOUND"], "counts": {}, "slot_status": [], "votes": "-"}
        else:
            recipe = self.recipes[vt]
            votes = [inspect(r.get(vt, []), recipe, icfg.get("slot_tolerance", 0.2),
                             icfg.get("check_slots", True)) for r, _, _ in frames]
            final = vote(votes)
            if not dec["sure"]:
                final = dict(final, ok=False,
                             problems=[f"BOX TYPE UNCERTAIN ({match_txt}) - check the box"] + final["problems"])
            if self.fixed_type and not final["ok"] and auto_sure and auto_best and auto_best != self.fixed_type:
                final = dict(final, problems=[f"THIS LOOKS LIKE A {auto_best} BOX - {self.fixed_type} is selected"]
                             + final["problems"])
        self.trigger.done(self.cur_sig, self.cur_anchor, ok=final["ok"])
        self.locked_type = vt
        if vt and vt != self.box_type:
            self.box_type = vt
            self.post("box_type", name=vt)
        self.final_overlay = final["slot_status"]
        annotated = frame.copy()
        if vt:
            draw_dets(annotated, frames[-1][0].get(vt, []), list(self.detectors[vt].names.values()), True)
            draw_slots(annotated, final["slot_status"])
        self._draw_overlay(annotated)
        self._finish(final, frame, annotated, vt, match_txt)

    def _finish(self, result, raw, annotated, variant, match_txt):
        if self.session is None or (variant and self.session.get("type") and variant != self.session["type"]
                                    and self.session["attempt"] > 0):
            self.trigger.new_box = True               # a different box type = a different box
            self._begin_box()
        s = self.session
        s["attempt"] += 1
        if variant:
            s["type"] = variant
        serial, qr, label, printed_now, note = "", "", None, False, ""
        if result["ok"]:
            if s["printed"]:
                # same box checked again (moved / touched) - never a second label for one box
                serial, qr, label = s["serial"], s["qr"], s["label"]
                note = "QR already printed for this box"
            else:
                serial, seq = self.store.next_serial(variant)
                now = datetime.now()
                try:
                    qr = self.printer.barcode_text(variant=variant, serial=serial, seq=seq, batch=self.batch,
                                                   station=self.cfg["station_name"], box_no=s["box_no"],
                                                   date=now.strftime("%d-%m-%Y"), time=now.strftime("%H:%M:%S"),
                                                   yymmdd=now.strftime("%y%m%d"))
                    label = self.printer.print_label(qr, variant, [serial, f"{now:%d-%m-%Y %H:%M}",
                                                                   self.cfg["station_name"]], box_no=s["box_no"])
                    printed_now = True
                    s.update(printed=True, qr=qr, serial=serial, label=label,
                             label_file=self.printer.last_png or "")
                except (PrintError, ValueError, KeyError) as e:
                    # a box without a label must never look OK
                    result = dict(result, ok=False, problems=[f"QR LABEL NOT PRINTED: {e}"])
                    serial, qr, label = "", "", None

        result = dict(result, variant=variant)
        if result["ok"]:
            self.lamp.ok()
        else:
            self.lamp.ng()

        self.store.save(self.cfg["station_name"], variant, self.batch, serial if printed_now else "", result,
                        printed_now, raw, annotated, barcode=qr if printed_now else "", type_match=match_txt,
                        box_no=s["box_no"], attempt=s["attempt"],
                        label_file=s.get("label_file", "") if printed_now else "")
        self.post("result", result=result, box_no=s["box_no"], attempt=s["attempt"], serial=serial, qr=qr,
                  label=label, printed_now=printed_now, note=note, image=annotated, match=match_txt,
                  label_file=s.get("label_file", "") if result["ok"] else "")

    # ------------------------------------------------------------------ commands from GUI
    def start_batch(self, batch=None):
        if batch:
            self.batch = batch
        self.trigger.reset()
        self.locked_type = None
        self.final_overlay = None
        self.session = None
        self.batch_active = True
        self.lamp.off()
        return True

    def end_batch(self):
        self.batch_active = False
        self.locked_type = None
        self.session = None
        self.trigger.reset()
        self.final_overlay = None
        self.lamp.off()

    def reinspect(self):
        self.manual_request = True

    def start_teach(self, recipe, frames=20):
        if recipe["name"] not in self.detectors:
            return False
        self.teacher = SlotTeacher(recipe, frames)
        return True

    def _teach_step(self, dets):
        ok, msg = self.teacher.add(dets)
        self.post("teach", text=msg, ok=ok)
        if self.teacher.done:
            slots, scale = self.teacher.result()
            self.teacher.recipe["slots"] = slots
            self.teacher.recipe["slot_scale"] = scale
            save_recipe(self.teacher.recipe)
            self.post("teach_done", n=len(slots), name=self.teacher.recipe["name"])
            self.teacher = None

    def start_learn(self, variant, frames=15):
        """Learn how the OTHER model(s) see a complete box of `variant` (box type fingerprint)."""
        if variant not in self.detectors:
            return False
        self.learner = {"variant": variant, "frames": [], "complete": 0, "need": frames}
        return True

    def _learn_step(self, results):
        L = self.learner
        v = L["variant"]
        own = self.clf.counts(results.get(v, []))
        exp = self.recipes[v]["expected"]
        L["frames"].append(results)
        if all(own.get(k, 0) == n for k, n in exp.items()):
            L["complete"] += 1
        self.post("learn", text=f"Learning {v} fingerprint {len(L['frames'])}/{L['need']} "
                                f"(complete in {L['complete']} frames)")
        if len(L["frames"]) < L["need"]:
            return
        self.learner = None
        if L["complete"] < L["need"] // 2:
            self.post("learn_done", variant=v, ok=False,
                      text=f"The {v} model did not see a complete {v} box in most frames "
                           f"({L['complete']}/{L['need']}).\nUse a COMPLETE {v} box, check that it really "
                           f"is a {v} box, and try again.\n\nNothing was changed.")
            return
        sig = learn_signature(v, L["frames"], tuple(self.clf.ignore))
        vd = self.cfg.setdefault("variant_detection", {})
        vd.setdefault("signatures", {})[v] = sig
        self.clf.cfg["signatures"] = vd["signatures"]
        txt = "\n".join(f"{m} model sees: " + ", ".join(f"{k} {n}" for k, n in s.items()) for m, s in sig.items())
        self.post("learn_done", variant=v, ok=True, text=f"{v} fingerprint saved.\n\n{txt}")

    def get_display(self):
        with self.frame_lock:
            return self.display

    def shutdown(self):
        self.lamp.close()
        if self.runner:
            self.runner.close()
        if self.cam:
            self.cam.close()


# =============================================================================
# Dashboard
# =============================================================================
class StationApp:
    def __init__(self, root):
        self.root = root
        self.cfg = load_config()
        self.recipes = list_recipes()
        self.msgs = queue.Queue()
        self.settings = None
        self.model_names = {}
        self.view = self.cfg.setdefault("view", {})
        for k, v in (("zoom", 1.0), ("pan_x", 0.5), ("pan_y", 0.5), ("follow_box", False)):
            self.view.setdefault(k, v)
        self._view_c = None
        self.shown_variant = None
        self._label_photo = None
        self._day_rows = {}
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.type_color = {v: TYPE_COLORS[i % len(TYPE_COLORS)] for i, v in enumerate(self.recipes)}

        root.title(f"Kit Box Inspection - {self.cfg['station_name']}")
        root.configure(bg=DARK)
        root.geometry("1600x900")
        try:
            root.state("zoomed")
        except tk.TclError:
            pass
        self._build_ui()

        self.worker = VisionWorker(self.cfg, self.msgs, self.recipes)
        self.refresh_day()
        self.worker.start()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(30, self.tick)
        self.root.after(2000, self.refresh_status)

    # ------------------------------------------------------------------ layout
    def _card(self, parent, title, **pack):
        f = tk.Frame(parent, bg=CARD, highlightthickness=0)
        f.pack(fill="x", **({"pady": (0, 6)} | pack))
        tk.Label(f, text=title, bg=CARD, fg=MUTED, font=ui_font(9, True), anchor="w").pack(fill="x", padx=10, pady=(6, 0))
        return f

    def _build_ui(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("Treeview", rowheight=26, font=ui_font(11), background="#f7f9fb", fieldbackground="#f7f9fb")
        st.configure("Treeview.Heading", font=ui_font(10, True))
        st.configure("Small.Treeview", rowheight=24, font=ui_font(10))

        # ---------------- top bar
        top = tk.Frame(self.root, bg=DARK)
        top.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(top, text="KIT BOX INSPECTION", fg="white", bg=DARK, font=ui_font(18, True)).pack(side="left")
        tk.Label(top, text="   Box type:", fg="white", bg=DARK, font=ui_font(13)).pack(side="left")
        choices = ["AUTO"] + list(self.recipes)
        sel = (self.cfg.get("variant_detection") or {}).get("select", "AUTO")
        self.mode_var = tk.StringVar(value=sel if sel in choices else "AUTO")
        st.configure("Mode.TCombobox", padding=4)
        self.mode_cb = ttk.Combobox(top, textvariable=self.mode_var, values=choices, state="readonly", width=7,
                                    font=ui_font(14, True), style="Mode.TCombobox")
        self.mode_cb.pack(side="left", padx=6)
        self.mode_cb.bind("<<ComboboxSelected>>", self.on_mode_change)
        self.root.option_add("*TCombobox*Listbox.font", ui_font(14, True))
        self.lbl_date = tk.Label(top, text="", fg="white", bg=DARK, font=ui_font(13, True))
        self.lbl_date.pack(side="left", padx=(14, 0))
        tk.Button(top, text="Engineer", command=self.open_engineer, font=ui_font(10)).pack(side="right")
        self.btn_pause = tk.Button(top, text="PAUSE", font=ui_font(10), width=8, command=self.toggle_pause)
        self.btn_pause.pack(side="right", padx=6)
        self.status = {}
        for key in ("camera", "model", "printer", "lamp"):
            lbl = tk.Label(top, text=f"{key.upper()}: --", fg="white", bg=GREY, font=ui_font(10, True), padx=8, pady=3)
            lbl.pack(side="right", padx=3)
            self.status[key] = lbl

        bottom = tk.Frame(self.root, bg=DARK)
        bottom.pack(side="bottom", fill="x", padx=10, pady=3)
        self.lbl_info = tk.Label(bottom, text="", bg=DARK, fg=MUTED, font=("Consolas", 10), anchor="w")
        self.lbl_info.pack(side="left")
        self.lbl_log = tk.Label(bottom, text="", bg=DARK, fg=AMBER, font=ui_font(10), anchor="e")
        self.lbl_log.pack(side="right")

        body = tk.Frame(self.root, bg=DARK)
        body.pack(fill="both", expand=True, padx=10)

        sw = self.root.winfo_screenwidth()
        panel_w = max(440, min(580, int(sw * 0.30)))
        self.panel_w = panel_w
        right = tk.Frame(body, bg=DARK, width=panel_w)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        left = tk.Frame(body, bg=DARK)
        left.pack(side="left", fill="both", expand=True)

        # ---------------- left bottom strip: today's counters + day list of boxes
        strip = tk.Frame(left, bg=DARK, height=250)
        strip.pack(side="bottom", fill="x", pady=(6, 0))
        strip.pack_propagate(False)
        cnt = tk.Frame(strip, bg=CARD)
        cnt.pack(side="left", fill="y", padx=(0, 6))
        self.lbl_cnt_title = tk.Label(cnt, text="TODAY  (boxes)", bg=CARD, fg=MUTED, font=ui_font(9, True))
        self.lbl_cnt_title.grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(6, 2))
        for j, h in enumerate(("OK", "NG", "TOTAL"), start=1):
            tk.Label(cnt, text=h, bg=CARD, fg=MUTED, font=ui_font(10, True), width=7).grid(row=1, column=j, pady=(0, 2))
        self.cnt_cells = {}
        rows = list(self.recipes) + ["ALL"]
        for i, v in enumerate(rows, start=2):
            fg = self.type_color.get(v, "white")
            tk.Label(cnt, text=v, bg=CARD, fg=fg, font=ui_font(15, True), width=6, anchor="w").grid(row=i, column=0, padx=10, pady=3, sticky="w")
            for j, (k, col) in enumerate((("OK", GREEN), ("NG", RED), ("TOTAL", GREY)), start=1):
                lab = tk.Label(cnt, text="0", bg=col, fg="white", font=ui_font(17, True), width=6)
                lab.grid(row=i, column=j, padx=3, pady=3)
                self.cnt_cells[(v, k)] = lab
        tk.Button(cnt, text="Open day files (Excel)", font=ui_font(9), command=self.open_csv_folder).grid(
            row=len(rows) + 2, column=0, columnspan=4, sticky="ew", padx=10, pady=(8, 6))

        hist = tk.Frame(strip, bg=CARD)
        hist.pack(side="left", fill="both", expand=True)
        hrow = tk.Frame(hist, bg=CARD)
        hrow.pack(fill="x", padx=10, pady=(6, 2))
        tk.Label(hrow, text="BOXES OF", bg=CARD, fg=MUTED, font=ui_font(9, True)).pack(side="left")
        self.day_var = tk.StringVar(value=self.today)
        self.day_cb = ttk.Combobox(hrow, textvariable=self.day_var, state="readonly", width=12, font=ui_font(10))
        self.day_cb.pack(side="left", padx=6)
        self.day_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_day())
        tk.Label(hrow, text="(double-click = picture)", bg=CARD, fg=MUTED, font=ui_font(9)).pack(side="left")
        tk.Button(hrow, text="Print QR of selected box", font=ui_font(9), command=self.print_selected_qr).pack(side="right")
        self.hist = ttk.Treeview(hist, columns=("no", "t", "type", "res", "info", "tries"), show="headings",
                                 height=7, style="Small.Treeview")
        for c, t, w, anc in (("no", "No.", 50, "center"), ("t", "Time", 75, "center"), ("type", "Box", 55, "center"),
                             ("res", "Result", 70, "center"), ("info", "Missing parts  /  QR code", 420, "w"),
                             ("tries", "Checks", 60, "center")):
            self.hist.heading(c, text=t)
            self.hist.column(c, width=w, minwidth=w, anchor=anc, stretch=(c == "info"))
        self.hist.tag_configure("OK", foreground=GREEN)
        self.hist.tag_configure("NG", foreground=RED)
        sb = ttk.Scrollbar(hist, orient="vertical", command=self.hist.yview)
        self.hist.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", pady=(0, 8))
        self.hist.pack(fill="both", expand=True, padx=(8, 0), pady=(0, 8))
        self.hist.bind("<Double-1>", self.open_box_image)

        # ---------------- video
        self.video_box = tk.Frame(left, bg="black")
        self.video_box.pack(side="top", fill="both", expand=True)
        self.video = tk.Label(self.video_box, bg="black", bd=0)
        self.video.place(relx=0, rely=0, relwidth=1, relheight=1)

        # ---------------- right panel
        self.banner = tk.Label(right, text="LOADING ...", bg=GREY, fg="white", font=ui_font(26, True), height=2)
        self.banner.pack(fill="x")
        self.sub = tk.Label(right, text="", bg=DARK, fg="#cfd8dc", font=ui_font(11), wraplength=panel_w - 10,
                            justify="center")
        self.sub.pack(fill="x", pady=(3, 5))

        # bottom of the panel first, so the QR card always keeps its place
        btns = tk.Frame(right, bg=DARK)
        btns.pack(fill="x", side="bottom", pady=(4, 0))
        self.btn_manual = tk.Button(btns, text="check now (only if needed)", font=ui_font(9), command=self.reinspect,
                                    state="disabled", fg="#555")
        self.btn_manual.pack(side="right")

        bc = tk.Frame(right, bg=CARD)
        bc.pack(fill="x", side="bottom", pady=(6, 0))
        self.lbl_bc_title = tk.Label(bc, text="QR LABEL  (printed automatically when the box is OK)", bg=CARD,
                                     fg=MUTED, font=ui_font(9, True), anchor="w")
        self.lbl_bc_title.pack(fill="x", padx=10, pady=(6, 0))
        self.lbl_label = tk.Label(bc, bg=CARD, bd=0)
        self.lbl_label.pack(padx=8, pady=(2, 0))
        self.lbl_code = tk.Label(bc, text="-", bg=CARD, fg=MUTED, font=ui_font(11, True), wraplength=panel_w - 20)
        self.lbl_code.pack(pady=(2, 2))
        prow = tk.Frame(bc, bg=CARD)
        prow.pack(fill="x", padx=10, pady=(2, 8))
        self.btn_print = tk.Button(prow, text="PRINT QR", font=ui_font(14, True), bg=BLUE, fg="white",
                                   activebackground="#0d47a1", activeforeground="white", width=14,
                                   state="disabled", command=self.print_current_qr)
        self.btn_print.pack(side="left")
        self.auto_print_var = tk.BooleanVar(value=bool(self.cfg["printer"].get("auto_print", False)))
        tk.Checkbutton(prow, text="Auto print every OK box", variable=self.auto_print_var, command=self._set_auto_print,
                       bg=CARD, fg="white", selectcolor="#3a4655", activebackground=CARD, activeforeground="white",
                       font=ui_font(10)).pack(side="left", padx=10)
        self._label_file = None

        tc = self._card(right, "BOX TYPE")
        self.lbl_type_title = tc.winfo_children()[0]
        self.lbl_type = tk.Label(tc, text="NO BOX", bg=CARD, fg=MUTED, font=ui_font(30, True))
        self.lbl_type.pack(pady=(0, 2))
        self.type_rows = {}
        for v in self.recipes:
            row = tk.Frame(tc, bg=CARD)
            row.pack(fill="x", padx=10, pady=2)
            tk.Label(row, text=f"{v} model", bg=CARD, fg="white", font=ui_font(10), width=10, anchor="w").pack(side="left")
            cv = tk.Canvas(row, width=60, height=16, bg="#3a4655", highlightthickness=0)
            cv.pack(side="left", fill="x", expand=True, padx=6)
            rect = cv.create_rectangle(0, 0, 0, 16, fill=GREY, width=0)
            pct = tk.Label(row, text="-", bg=CARD, fg="white", font=("Consolas", 11), width=5, anchor="e")
            pct.pack(side="left")
            self.type_rows[v] = (cv, rect, pct)
        tk.Frame(tc, bg=CARD, height=6).pack()

        self.tree = ttk.Treeview(right, columns=("need", "found", "st"), height=8)
        self.tree.heading("#0", text="Part")
        self.tree.heading("need", text="Need")
        self.tree.heading("found", text="Found")
        self.tree.heading("st", text="Status")
        self.tree.column("#0", width=panel_w - 200, minwidth=150, stretch=True)
        for c, w in (("need", 55), ("found", 60), ("st", 70)):
            self.tree.column(c, width=w, minwidth=w, anchor="center", stretch=False)
        self.tree.tag_configure("ok", foreground=GREEN)
        self.tree.tag_configure("ng", foreground=RED)
        self.tree.pack(fill="x")

        self.problems = tk.Listbox(right, height=3, font=ui_font(12, True), fg=RED)
        self.problems.pack(fill="x", pady=5)

    # ------------------------------------------------------------------ periodic
    def tick(self):
        frame = self.worker.get_display()
        if frame is not None:
            frame = self._view_crop(frame)
            w, h = max(self.video_box.winfo_width(), 320), max(self.video_box.winfo_height(), 240)
            fh, fw = frame.shape[:2]
            s = min(w / fw, h / fh)
            img = cv2.resize(frame, (max(1, int(fw * s)), max(1, int(fh * s))),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            self.video.configure(image=self._photo)

        while not self.msgs.empty():
            kind, kw = self.msgs.get_nowait()
            getattr(self, f"on_{kind}", lambda **_: None)(**kw)

        self._update_type_card()
        w = self.worker
        t = w.trigger
        cam = w.cam
        focus = f"   focus {cam.focus_text}  sharp {w.sharp:4.0f}" if cam else ""
        margin = f"   margin {w.type_info['margin']:.1f}" if w.type_info and w.type_info.get("present") else ""
        self.lbl_info.configure(text=f"FPS {w.fps:4.1f}   models {w.infer_ms:4.0f} ms   state {t.state:<8}"
                                     f"  still {t.stable_n:2d}/{w.cfg['trigger']['stable_frames']}"
                                     f"{margin}   lock {'ON' if self.cfg['camera'].get('lock_image') else 'off'}{focus}")
        self.root.after(30, self.tick)

    def on_mode_change(self, _event=None):
        sel = self.mode_var.get()
        self.cfg.setdefault("variant_detection", {})["select"] = sel
        save_config(self.cfg)
        self.worker.set_mode(sel)
        self._fill_parts({}, sel if sel in self.recipes else None)
        self.problems.delete(0, "end")
        self._qr_state("-", MUTED)
        self.on_log(f"Box type: {sel}" + ("  - found automatically by both models" if sel == "AUTO"
                                           else f"  - every box is checked as {sel}"))
        if self.worker.batch_active:
            self.on_ready()

    def _update_type_card(self):
        w = self.worker
        sel = self.mode_var.get()
        self.lbl_type_title.configure(text="BOX TYPE  -  AUTO (both models decide)" if sel == "AUTO" else
                                      f"BOX TYPE  -  {sel} SELECTED (bars: what both models see)")
        info = w.type_info
        shown = w.locked_type or w.box_type
        self.lbl_type.configure(text=shown or "NO BOX", fg=self.type_color.get(shown, MUTED))
        for v, (cv, rect, pct) in self.type_rows.items():
            m = info["match"].get(v, 0.0) if info and info.get("present") else 0.0
            cw = max(cv.winfo_width(), 10)
            cv.coords(rect, 0, 0, int(cw * m / 100), 16)
            cv.itemconfigure(rect, fill=self.type_color.get(v, GREEN) if v == shown else GREY)
            pct.configure(text=f"{m:3.0f}%" if info and info.get("present") else "-")

    def _view_crop(self, frame):
        """Screen zoom only (detection always runs on the full frame)."""
        H, W = frame.shape[:2]
        v = self.view
        box = self.worker.anchor_box if v.get("follow_box") else None
        if box:
            bx1, by1, bx2, by2 = box
            bw, bh = max(bx2 - bx1, 10), max(by2 - by1, 10)
            target = (min(W / (bw * 1.35), H / (bh * 1.35)), (bx1 + bx2) / 2, (by1 + by2) / 2)
            if self._view_c is None:
                self._view_c = target
            self._view_c = tuple(0.8 * a + 0.2 * b for a, b in zip(self._view_c, target))
            zoom, cx, cy = self._view_c
        elif v.get("follow_box") and self._view_c:
            zoom, cx, cy = self._view_c
        else:
            self._view_c = None
            zoom, cx, cy = v.get("zoom", 1.0), v.get("pan_x", 0.5) * W, v.get("pan_y", 0.5) * H
        zoom = max(1.0, min(6.0, zoom))
        if zoom <= 1.01:
            return frame
        cw, ch = W / zoom, H / zoom
        x1 = int(min(max(cx - cw / 2, 0), W - cw))
        y1 = int(min(max(cy - ch / 2, 0), H - ch))
        return frame[y1:y1 + int(ch), x1:x1 + int(cw)]

    def refresh_status(self):
        def work():
            p = self.worker.printer.status
            self.msgs.put(("status", {"key": "printer", "text": p,
                                      "color": GREEN if p in ("ONLINE", "FILE MODE") else RED}))
            l = self.worker.lamp.status
            self.msgs.put(("status", {"key": "lamp", "text": l,
                                      "color": GREEN if l == "ONLINE" else (GREY if l == "DISABLED" else RED)}))
        threading.Thread(target=work, daemon=True).start()
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self.today:                       # midnight: new day, numbering starts at 1
            follow = self.day_var.get() == self.today
            self.today = today
            self.worker.batch = f"B-{datetime.now():%y%m%d}"
            if follow:
                self.day_var.set(today)
            self.refresh_day()
        self.root.after(10000, self.refresh_status)

    # ------------------------------------------------------------------ day list
    def refresh_day(self):
        store = self.worker.store
        days = store.days()
        if self.today not in days:
            days = [self.today] + days
        self.day_cb.configure(values=days)
        day = self.day_var.get() or self.today
        boxes = store.day_boxes(day)
        self.hist.delete(*self.hist.get_children())
        self._day_rows = {}
        for b in boxes:
            if b["result"] == "OK":
                info = f"QR {b['serial'] or b['qr'] or '-'}"
                if b["tries"] > 1 and b["first_result"] == "NG":
                    info += f"   (fixed - first: {b['first_problem']})"
                res = "OK"
            else:
                info, res = (b["missing"] or "-"), "NOT OK"
            iid = self.hist.insert("", "end", values=(b["box_no"], b["time"], b["type"], res, info, b["tries"]),
                                   tags=(b["result"],))
            self._day_rows[iid] = b
        counts = store.day_counts(day)
        tot = {"OK": 0, "NG": 0}
        for v in self.recipes:
            c = counts.get(v, {"OK": 0, "NG": 0})
            self.cnt_cells[(v, "OK")].configure(text=str(c["OK"]))
            self.cnt_cells[(v, "NG")].configure(text=str(c["NG"]))
            self.cnt_cells[(v, "TOTAL")].configure(text=str(c["OK"] + c["NG"]))
        for c in counts.values():
            tot["OK"] += c["OK"]
            tot["NG"] += c["NG"]
        self.cnt_cells[("ALL", "OK")].configure(text=str(tot["OK"]))
        self.cnt_cells[("ALL", "NG")].configure(text=str(tot["NG"]))
        self.cnt_cells[("ALL", "TOTAL")].configure(text=str(tot["OK"] + tot["NG"]))
        d = datetime.strptime(day, "%Y-%m-%d")
        self.lbl_cnt_title.configure(text=("TODAY" if day == self.today else f"{d:%d-%m-%Y}") + "  (boxes)")
        nxt = store.next_box_no(self.today)
        self.lbl_date.configure(text=f"{datetime.now():%d-%m-%Y}   next box No. {nxt}")

    def open_box_image(self, _event=None):
        sel = self.hist.selection()
        b = self._day_rows.get(sel[0]) if sel else None
        if not b or not b.get("image"):
            return
        path = b["image"].replace("_raw.jpg", "_det.jpg")
        img = cv2.imread(path) if os.path.exists(path) else (cv2.imread(b["image"]) if os.path.exists(b["image"]) else None)
        if img is None:
            messagebox.showinfo("Picture", "No picture saved for this box.")
            return
        win = tk.Toplevel(self.root, bg=DARK)
        win.title(f"Box No. {b['box_no']}  {b['type']}  {b['result']}  {b['time']}")
        h, w = img.shape[:2]
        s = min(1200 / w, 750 / h, 1.0)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        win._ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        tk.Label(win, image=win._ph, bg=DARK).pack()
        txt = b["missing"] if b["result"] == "NG" else f"QR {b['qr']}"
        tk.Label(win, text=f"Box No. {b['box_no']}  -  {b['type']}  -  {b['result']}  -  {txt}", bg=DARK,
                 fg=GREEN if b["result"] == "OK" else RED, font=ui_font(13, True)).pack(pady=6)

    def open_csv_folder(self):
        path = DATA_DIR / "csv"
        try:
            os.startfile(str(path))                   # Windows Explorer
        except Exception:
            messagebox.showinfo("Day files", f"Day files are in:\n{path}")

    # ------------------------------------------------------------------ dashboard pieces
    def _show_label(self, label_bgr):
        if label_bgr is None:
            self._label_photo = None
            self.lbl_label.configure(image="")
            return
        maxw = self.panel_w - 40
        h, w = label_bgr.shape[:2]
        s = min(1.0, maxw / w, 150 / h)
        img = cv2.resize(label_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self._label_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.lbl_label.configure(image=self._label_photo)

    def _qr_state(self, text, color, label=None, title="QR LABEL  (made automatically when the box is OK)",
                  label_file=None):
        self._show_label(label)
        self.lbl_code.configure(text=text, fg=color)
        self.lbl_bc_title.configure(text=title)
        self._label_file = label_file if label is not None else None
        self.btn_print.configure(state="normal" if self._label_file else "disabled")

    def _fill_parts(self, counts, variant=None):
        self.tree.delete(*self.tree.get_children())
        variant = variant or self.shown_variant
        self.shown_variant = variant
        self.tree.heading("#0", text=f"Part ({variant})" if variant else "Part")
        recipe = self.recipes.get(variant)
        if not recipe:
            return
        for name, need in recipe["expected"].items():
            got = counts.get(name, 0) if counts else "-"
            ok = counts and got == need
            st = "OK" if ok else ("-" if not counts else "NG")
            self.tree.insert("", "end", text=name, values=(need, got, st),
                             tags=("ok" if ok else ("ng" if counts else ""),))

    # ------------------------------------------------------------------ worker messages
    def on_status(self, key, text, color):
        short = {"FILE MODE": "FILE", "CONNECTING": "..."}.get(text, text)
        self.status[key].configure(text=f"{key.upper()}: {short}", bg=color)

    def on_log(self, text):
        self.lbl_log.configure(text=f"{datetime.now():%H:%M:%S}  {text}")

    def on_fatal(self, text):
        messagebox.showerror("Error", text)

    def on_model_loaded(self, names):
        self.model_names = names
        for v, n in names.items():
            print(f"[{v}] model classes: {', '.join(n)}")
        problems = []
        for vname in self.recipes:
            mn = names.get(vname)
            if mn is None:
                problems.append(f"No model loaded for {vname} - check \"model\" path in recipes/{vname}.json")
                continue
            unknown = [c for c in self.recipes[vname]["expected"] if c not in mn]
            if unknown:
                problems.append(f"The {vname} model does not know these parts: {unknown}\n"
                                f"Fix \"expected\" or \"class_map\" in recipes/{vname}.json")
        if problems:
            messagebox.showerror("Recipe / model problem", "\n\n".join(problems))
            self.banner.configure(text="SETUP\nPROBLEM", bg=RED)
            return
        self.worker.start_batch()                     # fully automatic: start working at once
        self.btn_manual.configure(state="normal")
        self.on_ready()
        self.on_log("Models running together: " + " + ".join(names) + " - automatic mode")
        untaught = [v for v in self.recipes if not self.recipes[v].get("slots")]
        if untaught:
            self.root.after(4000, lambda: self.on_log(
                f"Pocket positions not taught for {', '.join(untaught)} - position check is OFF"))
        self.root.after(500, self._refresh_settings_model)

    def _refresh_settings_model(self):
        if self.settings:
            self.settings.build_detection()

    def on_box_type(self, name):
        self._view_c = None
        busy = self.worker.trigger.state in (INSPECT, RESULT)
        if not busy and name:
            self._fill_parts({}, name)
        self._refresh_settings_model()

    def on_box_in(self, variant=None):
        self.banner.configure(text=f"BOX DETECTED\n{variant or ''}".strip(), bg=BLUE)
        self.sub.configure(text="hold still - checking starts by itself", fg="#cfd8dc")
        self.problems.delete(0, "end")
        self._qr_state("waiting for result ...", MUTED)
        if variant:
            self._fill_parts({}, variant)

    def on_inspecting(self, variant=None, box_no=None):
        self.banner.configure(text=f"CHECKING\nBOX No. {box_no}  {variant or ''}".strip(), bg=AMBER)
        self.sub.configure(text="both models checking the box ...", fg="#cfd8dc")
        self.problems.delete(0, "end")
        if variant:
            self._fill_parts({}, variant)

    def on_ready(self):
        self.banner.configure(text="PLACE BOX", bg=GREY)
        sel = self.mode_var.get()
        what = "KIT_A or KIT_B - type found automatically" if sel == "AUTO" else f"{sel} boxes (selected)"
        self.sub.configure(text=f"{what}  -  next box No. {self.worker.store.next_box_no()}", fg="#cfd8dc")
        if self._label_photo is not None:
            self.lbl_bc_title.configure(text="LAST QR LABEL  (previous box)")
            self.lbl_code.configure(fg=MUTED)

    def on_result(self, result, box_no, attempt, serial, qr, label, printed_now, note, image, match, label_file=""):
        ok = result["ok"]
        variant = result.get("variant")
        self.banner.configure(text=(f"BOX No. {box_no}  {variant}\nOK" if ok else
                                    f"BOX No. {box_no}  {variant or ''}\nNOT OK"), bg=GREEN if ok else RED)
        tries = f"check {attempt}   |   " if attempt > 1 else ""
        if ok:
            self.sub.configure(text=f"{tries}{note or 'QR made - press PRINT QR'}   -   take the box away",
                               fg="#cfd8dc")
        else:
            self.sub.configure(text=f"{tries}NO QR  -  put the missing part in, it is checked again by itself",
                               fg="#ffcdd2")
        if variant:
            self._fill_parts(result["counts"], variant)
        self.problems.delete(0, "end")
        for p in result["problems"]:
            self.problems.insert("end", short_problems([p]))
        if ok:
            self._qr_state(f"Box {box_no}:  {serial or qr}", GREEN, label,
                           "QR LABEL  - already made for this box" if note else "QR LABEL  - READY",
                           label_file=label_file or self.worker.printer.find_label(serial))
            if printed_now and self.auto_print_var.get():
                self.print_current_qr()
        else:
            self._qr_state(f"Box {box_no}:  NO QR  -  box NOT OK", RED)
        if self.day_var.get() != self.today:
            self.day_var.set(self.today)
        self.refresh_day()

    # ------------------------------------------------------------------ PRINT QR
    def _set_auto_print(self):
        self.cfg["printer"]["auto_print"] = bool(self.auto_print_var.get())
        save_config(self.cfg)
        self.on_log("Auto print " + ("ON - every OK box is printed at once" if self.auto_print_var.get() else "OFF"))

    def _print_file(self, path, what):
        self.on_log(f"Printing {what} ...")

        def work():
            try:
                done = self.worker.printer.print_now(path)
                self.msgs.put(("log", {"text": f"QR {what}: {done}"}))
            except Exception as e:
                self.msgs.put(("print_error", {"text": f"QR {what} NOT printed:\n{e}"}))
        threading.Thread(target=work, daemon=True).start()

    def on_print_error(self, text):
        self.on_log(text.replace("\n", " "))
        messagebox.showerror("Print QR", text + "\n\nCheck that the printer is switched on and set as the Windows "
                                               "default printer (or set \"windows_printer\" in config.json).")

    def print_current_qr(self):
        if not self._label_file:
            messagebox.showinfo("Print QR", "There is no QR to print - only OK boxes get a QR.")
            return
        self._print_file(self._label_file, self.lbl_code.cget("text"))

    def print_selected_qr(self):
        sel = self.hist.selection()
        b = self._day_rows.get(sel[0]) if sel else None
        if not b:
            messagebox.showinfo("Print QR", "Select a box in the list first.")
            return
        if b["result"] != "OK":
            messagebox.showinfo("Print QR", f"Box No. {b['box_no']} is NOT OK - it has no QR.")
            return
        path = b.get("label_file") or self.worker.printer.find_label(b.get("serial"))
        if not path or not os.path.exists(path):
            messagebox.showerror("Print QR", f"Label file of box No. {b['box_no']} not found in data/labels.")
            return
        self._print_file(path, f"box {b['box_no']} ({b.get('serial') or b['type']})")

    def on_test_label(self, label):
        self._qr_state("TEST LABEL", AMBER, label, label_file=self.worker.printer.last_png)

    def on_teach(self, text, ok):
        self.sub.configure(text=f"TEACH: {text}", fg=GREEN if ok else AMBER)

    def on_teach_done(self, n, name):
        self.sub.configure(fg="#cfd8dc")
        fresh = list_recipes()
        self.recipes[name]["slots"] = fresh[name]["slots"]
        self.recipes[name]["slot_scale"] = fresh[name]["slot_scale"]
        messagebox.showinfo("Teach complete", f"{n} pocket positions saved for {name}.")

    def on_learn(self, text):
        self.sub.configure(text=text, fg=AMBER)

    def on_learn_done(self, variant, ok, text):
        self.sub.configure(text="", fg="#cfd8dc")
        if ok:
            save_config(self.cfg)
            messagebox.showinfo("Box type fingerprint", text)
        else:
            messagebox.showwarning("Box type fingerprint", text)

    def reinspect(self):
        if self.worker.batch_active:
            self.worker.reinspect()

    def toggle_pause(self):
        if self.worker.batch_active:
            self.worker.end_batch()
            self.btn_pause.configure(text="RESUME", bg=AMBER)
            self.banner.configure(text="PAUSED", bg=GREY)
            self.sub.configure(text="press RESUME to continue automatic checking")
        else:
            self.worker.start_batch()
            self.btn_pause.configure(text="PAUSE", bg="SystemButtonFace" if os.name == "nt" else "#d9d9d9")
            self.on_ready()

    # ------------------------------------------------------------------ engineer
    def open_engineer(self):
        if self.settings:
            self.settings.lift()
            return
        pw = simpledialog.askstring("Engineer mode", "Password:", show="*", parent=self.root)
        expected = os.environ.get("ENGINEER_PASSWORD")
        if expected and pw == expected:
            self.settings = SettingsWindow(self)
        elif pw is not None:
            messagebox.showerror("Engineer mode", "Wrong password")

    def save_config_now(self):
        save_config(self.cfg)

    def _work_variant(self):
        """Box type for engineer actions = the box under the camera (detected automatically)."""
        return self.worker.locked_type or self.worker.box_type

    def teach(self):
        name = self._work_variant()
        recipe = self.recipes.get(name)
        if not recipe:
            messagebox.showwarning("Teach", "No box detected - place a complete box first.")
            return
        if not messagebox.askokcancel("Teach pocket positions",
                                      f"Box under the camera: {name} (detected automatically).\n\n"
                                      f"Teach pockets for {name}? The box must be COMPLETE and correctly "
                                      f"packed, and stay still.\n\nThe station learns from 20 good frames."):
            return
        if not self.worker.start_teach(recipe, 20):
            messagebox.showerror("Teach", f"No model loaded for {name}.")

    def learn_fingerprint(self):
        """Engineer tells the station which COMPLETE box is under the camera; the station
        records how the other model sees it. Do this once per box type."""
        win = tk.Toplevel(self.root, bg=DARK)
        win.title("Learn box type fingerprint")
        win.transient(self.root)
        tk.Label(win, text="Place ONE COMPLETE box under the camera,\nthen press its type:",
                 bg=DARK, fg="white", font=ui_font(13)).pack(padx=20, pady=(16, 10))
        row = tk.Frame(win, bg=DARK)
        row.pack(pady=(0, 16))

        def go(v):
            win.destroy()
            if self.worker.start_learn(v, 15):
                self.on_log(f"Learning {v} fingerprint - keep the box still ...")

        for v in self.recipes:
            tk.Button(row, text=v, font=ui_font(16, True), width=8, bg=self.type_color[v], fg="white",
                      command=lambda v=v: go(v)).pack(side="left", padx=8)
        tk.Button(win, text="Cancel", command=win.destroy).pack(pady=(0, 12))

    def clear_slots(self):
        name = self._work_variant()
        if name in self.recipes and messagebox.askyesno("Clear", f"Delete taught pockets for {name}?"):
            self.recipes[name]["slots"] = []
            self.recipes[name]["slot_scale"] = 0
            save_recipe(self.recipes[name])
            self.on_log(f"Pocket positions cleared for {name}")
        elif name not in self.recipes:
            messagebox.showwarning("Clear", "No box detected - place the box whose pockets you want to clear.")

    # ---- automatic check timing (Engineer > Tools)
    def set_trigger_value(self, key, value):
        self.cfg["trigger"][key] = value
        if self.settings:
            self.settings.save_config_later()

    # ---- focus (called from the Engineer window)
    def autofocus(self):
        if not self.worker.cam:
            self.on_log("Camera offline")
            return
        self.worker.autofocus()

    def on_focus_locked(self, value):
        c = self.cfg["camera"]
        c["focus_mode"] = "fixed"
        store_focus(c, value)
        save_config(self.cfg)
        if self.settings:
            self.settings.on_focus_locked(value)
        self.on_log(f"Autofocus done - focus locked at {value} (saved)")

    def set_focus_value(self, value):
        cam = self.worker.cam
        if not cam:
            return
        value = cam.set_focus(value)
        c = self.cfg["camera"]
        c["focus_mode"] = "fixed"
        store_focus(c, value)
        if self.settings:
            self.settings.save_config_later()

    def set_continuous_af(self, on):
        cam = self.worker.cam
        c = self.cfg["camera"]
        if on:
            c["focus_mode"] = "continuous"
            if cam:
                cam.set_continuous_af()
            self.on_log("Continuous autofocus ON (not recommended during production)")
        else:
            c["focus_mode"] = "fixed"
            if cam:
                cam.set_focus(cam.lens if cam.lens else cam.focus)
                store_focus(c, cam.focus)
            self.on_log(f"Continuous autofocus OFF - focus fixed at {c.get('manual_focus')}")
        save_config(self.cfg)

    def toggle_labels(self):
        self.worker.show_labels = not self.worker.show_labels

    # ---- confidence (saved in that box type's recipe)
    def _model_block(self, name):
        if name not in self.recipes:
            return None
        return self.recipes[name].setdefault("model", {})

    def _save_recipe_later(self, name):
        if getattr(self, "_recipe_job", None):
            self.root.after_cancel(self._recipe_job)
        self._recipe_job = self.root.after(1000, lambda: save_recipe(self.recipes[name]))

    def set_conf(self, value, name=None):
        name = name or self.worker.variant
        det, mb = self.worker.detectors.get(name), self._model_block(name)
        if det and mb is not None:
            det.conf = round(min(0.95, max(0.05, value)), 2)
            mb["conf"] = det.conf
            self._save_recipe_later(name)

    def set_part_conf(self, part, value, name=None):
        name = name or self.worker.variant
        det, mb = self.worker.detectors.get(name), self._model_block(name)
        if det and mb is not None:
            det.class_conf[part] = round(min(0.95, max(0.05, value)), 2)
            mb["class_conf"] = dict(det.class_conf)
            self._save_recipe_later(name)

    def reset_part_conf(self, name=None):
        name = name or self.worker.variant
        det, mb = self.worker.detectors.get(name), self._model_block(name)
        if det and mb is not None:
            det.class_conf.clear()
            mb.pop("class_conf", None)
            save_recipe(self.recipes[name])
            self.on_log(f"{name}: per-part confidence reset")

    def save_frame(self):
        raw = self.worker.last_raw
        if raw is None:
            return
        name = self._work_variant() or "UNKNOWN"
        d = DATA_DIR / "captures" / name
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
        cv2.imwrite(str(path), raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.on_log(f"Saved {path.name}")

    def test_print(self):
        def work():
            try:
                now = datetime.now()
                code = f"TEST|{now:%d-%m-%Y %H:%M:%S}|{self.cfg['station_name']}"
                label = self.worker.printer.print_label(code, "TEST", [f"{now:%d-%m-%Y %H:%M:%S}",
                                                                       self.cfg["station_name"]], box_no=0)
                self.msgs.put(("log", {"text": "Test label sent"}))
                self.msgs.put(("test_label", {"label": label}))
            except PrintError as e:
                self.msgs.put(("log", {"text": str(e)}))
        threading.Thread(target=work, daemon=True).start()

    def test_lamp(self):
        lamp = self.worker.lamp

        def work():
            for cmd in ("G", "A", "R", "O"):
                lamp.set(cmd)
                time.sleep(1.2)
        threading.Thread(target=work, daemon=True).start()

    def on_close(self):
        if not messagebox.askyesno("Exit", "Close the inspection station?"):
            return
        self.worker.running = False
        if self.settings:
            self.settings.close()
        self.worker.join(timeout=3)                  # let the camera / models stop cleanly
        self.worker.lamp.close()
        self.root.destroy()


def main():
    import sys
    if "--classic" not in sys.argv:
        # default: the web dashboard in the browser (http://localhost:5050)
        import web_station
        web_station.main()
        return
    root = tk.Tk()                      # old desktop window:  python station.py --classic
    StationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()