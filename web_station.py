"""
Box Kitting Inspection - WEB DASHBOARD (open http://localhost:5050)
======================================================================
Same inspection engine as station.py (both models on every frame, automatic box type or
KIT_A / KIT_B selected, automatic check when a box lies still, QR for OK boxes, day-wise records),
shown as a dashboard in the web browser:

    header       logo, station, status (camera fps, models, box state, printer), clock
    live camera  video with detections
    banner       big OK / NOT OK / CHECKING / PLACE BOX with the box type
    batch        batch id, boxes / OK / NOT OK of the batch, box type (AUTO / KIT_A / KIT_B),
                 NEW BATCH, END BATCH
    result       OK + QR + serial + PRINT LABEL, or NOT OK + what is missing
    last result  picture of the last checked box
    counters     TODAY / OK / NOT OK / YIELD (RESET COUNT only resets the screen counters)
    recent       boxes of the selected day; click a row = picture, print icon = print its QR

A small window "Station" stays open on the PC: closing it stops the station. The Engineer
settings (camera, focus, confidence, teach, fingerprint, printer test) open as the same settings
window as before, from the Engineer button on the dashboard.

Run:  python web_station.py     (or double-click RUN_STATION.bat)
Settings in config.json "web": {"port": 5050, "host": "127.0.0.1", "open_browser": true}
    host "0.0.0.0" lets other PCs in the network open the dashboard (http://<station-ip>:5050).
"""

import json
import os
import queue
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tkinter import messagebox, simpledialog
from urllib.parse import parse_qs, urlparse

import cv2

import station
from core.barcode import qr_matrix
from core.config import ROOT, list_recipes, load_config, save_config
from core.printer import PrintError
from core.settings_window import SettingsWindow
from core.storage import short_problems
from core.trigger import EMPTY, INSPECT, RESULT, SETTLING_B

WEB_DIR = ROOT / "web"


class WebApp(station.StationApp):
    """Runs the inspection worker and keeps the dashboard state. Reuses the Engineer functions
    of the desktop station (teach, fingerprint, focus, confidence, printer test ...)."""

    def __init__(self, root):
        self.root = root
        self.cfg = load_config()
        self.recipes = list_recipes()
        self.msgs = queue.Queue()
        self.cmds = queue.Queue()                   # actions from the browser -> Tk thread
        self.settings = None
        self.model_names = {}
        self.view = self.cfg.setdefault("view", {})
        for k, v in (("zoom", 1.0), ("pan_x", 0.5), ("pan_y", 0.5), ("follow_box", False)):
            self.view.setdefault(k, v)
        self.type_color = {v: station.TYPE_COLORS[i % len(station.TYPE_COLORS)] for i, v in enumerate(self.recipes)}
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.wcfg = {"port": 5050, "host": "127.0.0.1", "open_browser": True}
        self.wcfg.update(self.cfg.get("web") or {})

        self.lock = threading.Lock()
        self.status = {"camera": ("CONNECTING", "warn"), "model": ("LOADING", "warn"),
                       "printer": ("-", "warn"), "lamp": ("-", "off")}
        self.banner = {"kind": "idle", "title": "STARTING", "text": "loading the models ...", "type": ""}
        self.result = None
        self.last = None
        self.last_jpg = None
        self.last_ver = 0
        self.log = ""
        self.log_t = 0.0
        self.alert = None                           # message the browser shows once
        self.alert_id = 0
        self.paused = False
        self.batch_ver = 0

        self.worker = station.VisionWorker(self.cfg, self.msgs, self.recipes)
        self.worker.batch = self._new_batch_id()
        self.worker.start()

        self._build_window()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(30, self.pump)
        self.root.after(2000, self.refresh_status)

    # ------------------------------------------------------------------ small control window
    def _build_window(self):
        r = self.root
        r.title("Station")
        r.configure(bg=station.DARK)
        r.geometry("420x190")
        r.attributes("-topmost", False)
        url = f"http://localhost:{self.wcfg['port']}"
        tk.Label(r, text="Box Kitting Inspection", fg="white", bg=station.DARK,
                 font=station.ui_font(14, True)).pack(pady=(14, 2))
        tk.Label(r, text=f"Dashboard: {url}", fg="#90caf9", bg=station.DARK,
                 font=station.ui_font(11)).pack()
        self.win_status = tk.Label(r, text="loading models ...", fg=station.MUTED, bg=station.DARK,
                                   font=station.ui_font(10))
        self.win_status.pack(pady=4)
        row = tk.Frame(r, bg=station.DARK)
        row.pack(pady=6)
        tk.Button(row, text="Open dashboard", width=15, command=lambda: webbrowser.open(url)).pack(side="left", padx=4)
        tk.Button(row, text="Engineer", width=10, command=self.open_engineer).pack(side="left", padx=4)
        tk.Button(row, text="Stop station", width=12, command=self.on_close).pack(side="left", padx=4)
        tk.Label(r, text="Keep this window open - closing it stops the station.", fg=station.MUTED,
                 bg=station.DARK, font=station.ui_font(9)).pack()

    # ------------------------------------------------------------------ helpers
    def _new_batch_id(self, typ=None):
        t = typ or self.cfg.get("variant_detection", {}).get("select", "AUTO")
        t = t if t in self.recipes else "MIX"
        return f"{t}-{datetime.now():%y%m%d-%H%M%S}"

    def set_log(self, text):
        with self.lock:
            self.log = f"{datetime.now():%H:%M:%S}  {text}"
            self.log_t = time.time()

    def set_alert(self, text):
        with self.lock:
            self.alert_id += 1
            self.alert = {"id": self.alert_id, "text": text}

    # ------------------------------------------------------------------ main loop on the Tk thread
    def pump(self):
        while not self.msgs.empty():
            kind, kw = self.msgs.get_nowait()
            try:
                getattr(self, f"on_{kind}", lambda **_: None)(**kw)
            except Exception as e:                   # never stop the station for a display error
                print("message", kind, "failed:", e)
        while not self.cmds.empty():
            fn, args = self.cmds.get_nowait()
            try:
                fn(*args)
            except Exception as e:
                self.set_alert(f"Action failed: {e}")
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self.today:
            self.today = today
        self.root.after(40, self.pump)

    def refresh_status(self):
        def work():
            p = self.worker.printer.status
            self.msgs.put(("status", {"key": "printer", "text": p,
                                      "color": station.GREEN if p in ("ONLINE", "FILE MODE") else station.RED}))
            l = self.worker.lamp.status
            self.msgs.put(("status", {"key": "lamp", "text": l,
                                      "color": station.GREEN if l == "ONLINE" else (station.GREY if l == "DISABLED" else station.RED)}))
        threading.Thread(target=work, daemon=True).start()
        self.root.after(10000, self.refresh_status)

    # ------------------------------------------------------------------ worker messages
    def on_status(self, key, text, color):
        lvl = "ok" if color == station.GREEN else ("bad" if color == station.RED else
                                                    ("off" if color == station.GREY else "warn"))
        with self.lock:
            self.status[key] = (text, lvl)

    def on_log(self, text):
        self.set_log(text)

    def on_fatal(self, text):
        self.set_alert(text)
        self.set_log(text.splitlines()[0])

    def on_model_loaded(self, names):
        self.model_names = names
        problems = []
        for v in self.recipes:
            mn = names.get(v)
            if mn is None:
                problems.append(f"No model loaded for {v}")
                continue
            unknown = [c for c in self.recipes[v]["expected"] if c not in mn]
            if unknown:
                problems.append(f"The {v} model does not know these parts: {unknown}")
        if problems:
            self.set_alert("Recipe / model problem:\n" + "\n".join(problems))
            self.banner = {"kind": "ng", "title": "SETUP", "text": "recipe / model problem", "type": ""}
            return
        self.worker.start_batch(self.worker.batch)
        self.on_ready()
        self.set_log("Models running together: " + " + ".join(names) + " - automatic mode")
        self.win_status.configure(text="running - " + " + ".join(names))

    def on_box_type(self, name):
        pass

    def on_box_in(self, variant=None):
        with self.lock:
            self.banner = {"kind": "box", "title": "BOX DETECTED", "text": "hold still - checking starts by itself",
                           "type": variant or ""}
            self.result = None

    def on_inspecting(self, variant=None, box_no=None):
        with self.lock:
            self.banner = {"kind": "checking", "title": "CHECKING", "text": f"Box No. {box_no} - both models checking",
                           "type": variant or ""}
            self.result = None

    def on_ready(self):
        sel = self.cfg.get("variant_detection", {}).get("select", "AUTO")
        what = "KIT_A or KIT_B - type found automatically" if sel == "AUTO" else f"{sel} boxes (selected)"
        with self.lock:
            if self.paused:
                self.banner = {"kind": "idle", "title": "PAUSED", "text": "press NEW BATCH to continue", "type": ""}
            else:
                self.banner = {"kind": "idle", "title": "PLACE BOX",
                               "text": f"{what} - next box No. {self.worker.store.next_box_no()}", "type": ""}

    def on_result(self, result, box_no, attempt, serial, qr, label, printed_now, note, image, match, label_file=""):
        ok = result["ok"]
        variant = result.get("variant") or ""
        recipe = self.recipes.get(variant)
        parts = []
        if recipe:
            for name, need in recipe["expected"].items():
                got = result["counts"].get(name, 0)
                parts.append({"name": name, "need": need, "found": got, "ok": got == need})
        lf = label_file or (self.worker.printer.find_label(serial) if ok else "")
        ok_, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80]) if image is not None else (False, None)
        with self.lock:
            if ok:
                text = (note + " - remove box") if note else "Box OK - apply QR label and remove box"
            else:
                text = "NO QR - put the missing part in, it is checked again by itself"
            self.banner = {"kind": "ok" if ok else "ng", "title": "OK" if ok else "NOT OK", "text": text,
                           "type": variant, "box_no": box_no}
            self.result = {"ok": ok, "box_no": box_no, "type": variant, "serial": serial, "qr": qr,
                           "label": os.path.basename(lf) if lf else "", "checks": attempt, "match": match,
                           "problems": [short_problems([p]) for p in result["problems"]], "parts": parts,
                           "time": datetime.now().strftime("%H:%M:%S"), "note": note}
            self._label_file = lf
            if ok_:
                self.last_jpg = jpg.tobytes()
                self.last_ver += 1
                self.last = {"ok": ok, "type": variant, "box_no": box_no, "time": self.result["time"], "v": self.last_ver}
            self.batch_ver += 1
        if ok and printed_now and self.cfg["printer"].get("auto_print"):
            self.print_file(lf, f"box {box_no}")

    def on_test_label(self, label):
        self.set_log("Test label made (data/labels)")

    def on_teach(self, text, ok):
        self.set_log(f"TEACH: {text}")

    def on_learn(self, text):
        self.set_log(text)

    def on_teach_done(self, n, name):
        fresh = list_recipes()
        self.recipes[name]["slots"] = fresh[name]["slots"]
        self.recipes[name]["slot_scale"] = fresh[name]["slot_scale"]
        self.set_log(f"Teach complete: {n} pocket positions saved for {name}")
        messagebox.showinfo("Teach complete", f"{n} pocket positions saved for {name}.", parent=self.root)

    def on_learn_done(self, variant, ok, text):
        if ok:
            save_config(self.cfg)
        self.set_log(text.splitlines()[0])
        (messagebox.showinfo if ok else messagebox.showwarning)("Box type fingerprint", text, parent=self.root)

    def on_focus_locked(self, value):
        super().on_focus_locked(value)

    def on_print_error(self, text):
        self.set_alert(text)
        self.set_log(text.replace("\n", " "))

    def _refresh_settings_model(self):
        if self.settings:
            self.settings.build_detection()

    # ------------------------------------------------------------------ actions (Tk thread)
    def print_file(self, path, what):
        if not path or not os.path.exists(path):
            self.set_alert("Label file not found - only OK boxes have a QR label.")
            return
        self.set_log(f"Printing QR of {what} ...")

        def work():
            try:
                done = self.worker.printer.print_now(path)
                self.msgs.put(("log", {"text": f"QR {what}: {done}"}))
            except Exception as e:
                self.msgs.put(("print_error", {"text": f"QR {what} NOT printed: {e}"}))
        threading.Thread(target=work, daemon=True).start()

    def act_print_current(self):
        if not self.result or not self.result.get("ok"):
            self.set_alert("There is no QR to print - only OK boxes get a QR.")
            return
        self.print_file(getattr(self, "_label_file", ""), f"box {self.result['box_no']}")

    def act_print_box(self, day, box_no):
        for b in self.worker.store.day_boxes(day):
            if str(b["box_no"]) == str(box_no):
                if b["result"] != "OK":
                    self.set_alert(f"Box No. {box_no} is NOT OK - it has no QR.")
                    return
                path = b.get("label_file") or self.worker.printer.find_label(b.get("serial"))
                self.print_file(path, f"box {box_no} ({b.get('serial') or b['type']})")
                return
        self.set_alert(f"Box No. {box_no} not found.")

    def act_mode(self, sel):
        if sel not in ["AUTO"] + list(self.recipes):
            return
        self.cfg.setdefault("variant_detection", {})["select"] = sel
        save_config(self.cfg)
        self.worker.set_mode(sel)
        with self.lock:
            self.result = None
        self.set_log(f"Box type: {sel}" + ("  - found automatically by both models" if sel == "AUTO"
                                            else f"  - every box is checked as {sel}"))
        if self.worker.batch_active:
            self.on_ready()

    def act_new_batch(self):
        self.worker.batch = self._new_batch_id()
        self.paused = False
        self.worker.start_batch(self.worker.batch)
        with self.lock:
            self.result = None
            self.batch_ver += 1
        self.set_log(f"New batch {self.worker.batch}")
        self.on_ready()

    def act_end_batch(self):
        c = self.worker.store.batch_counts(self.worker.batch)
        self.worker.end_batch()
        self.paused = True
        self.set_log(f"Batch {self.worker.batch} ended: {c['boxes']} boxes, {c['ok']} OK, {c['ng']} NOT OK")
        self.on_ready()

    def act_reset_count(self):
        self.cfg["counter_reset"] = datetime.now().isoformat(timespec="seconds")
        save_config(self.cfg)
        self.set_log("Counters reset (the day list and files keep everything)")

    def act_auto_print(self, on):
        self.cfg["printer"]["auto_print"] = bool(on)
        save_config(self.cfg)
        self.set_log("Auto print " + ("ON - every OK box is printed at once" if on else "OFF"))

    def act_check_now(self):
        if self.worker.batch_active:
            self.worker.reinspect()

    def act_engineer(self):
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(300, lambda: self.root.attributes("-topmost", False))
        self.open_engineer()
        if self.settings:
            self.settings.win.attributes("-topmost", True)

    def on_close(self):
        if not messagebox.askyesno("Stop station", "Stop the inspection station?", parent=self.root):
            return
        self.worker.running = False
        if self.settings:
            self.settings.close()
        self.worker.join(timeout=3)
        self.worker.lamp.close()
        self.root.destroy()
        os._exit(0)

    # ------------------------------------------------------------------ state for the browser
    def counts_since_reset(self):
        boxes = self.worker.store.day_boxes(self.today)
        reset = self.cfg.get("counter_reset", "")
        if reset[:10] == self.today:
            boxes = [b for b in boxes if b["time"] >= reset[11:19]]
        ok = sum(1 for b in boxes if b["result"] == "OK")
        n = len(boxes)
        return {"today": n, "ok": ok, "ng": n - ok, "yield": round(100.0 * ok / n, 1) if n else None}

    def state(self, day=None):
        w = self.worker
        t = w.trigger
        info = w.type_info or {}
        sel = self.cfg.get("variant_detection", {}).get("select", "AUTO")
        store = w.store
        day = day or self.today
        recent = []
        for b in store.day_boxes(day)[:200]:
            recent.append({"no": b["box_no"], "time": b["time"], "type": b["type"], "result": b["result"],
                           "serial": b["serial"] or "", "missing": b["missing"] if b["result"] == "NG" else "",
                           "checks": b["tries"],
                           "fixed": b["first_problem"] if b["tries"] > 1 and b["first_result"] == "NG" else "",
                           "image": bool(b.get("image"))})
        phase = {EMPTY: "empty", SETTLING_B: "box", INSPECT: "checking", RESULT: "result"}.get(t.state, t.state)
        cam = w.cam
        with self.lock:
            st = {
                "station": self.cfg.get("station_name", ""),
                "time": datetime.now().strftime("%H:%M:%S"),
                "date": datetime.now().strftime("%d-%m-%Y"),
                "status": {k: {"text": v[0], "lvl": v[1]} for k, v in self.status.items()},
                "fps": round(w.fps, 1),
                "models": {v: (v in self.model_names) for v in self.recipes},
                "device": (next(iter(w.detectors.values())).device_name if w.detectors else ""),
                "phase": "paused" if not w.batch_active else phase,
                "still": f"{min(t.stable_n, int(self.cfg['trigger'].get('stable_frames', 10)))}/"
                         f"{self.cfg['trigger'].get('stable_frames', 10)}",
                "box_type": w.locked_type or w.box_type or "",
                "match": {k: round(v) for k, v in (info.get("match") or {}).items()} if info.get("present") else {},
                "mode": sel, "choices": ["AUTO"] + list(self.recipes),
                "banner": self.banner, "result": self.result, "last": self.last,
                "batch": dict(store.batch_counts(w.batch), id=w.batch, active=w.batch_active),
                "counts": self.counts_since_reset(),
                "day": day, "days": sorted(set(store.days()) | {self.today}, reverse=True),
                "recent": recent,
                "auto_print": bool(self.cfg["printer"].get("auto_print")),
                "printer_name": self.cfg["printer"].get("windows_printer") or "Windows default printer",
                "log": self.log if time.time() - self.log_t < 30 else "",
                "alert": self.alert,
                "camera_text": (f"focus {cam.focus_text}" if cam else "camera offline"),
            }
        return st


# =============================================================================
# HTTP server
# =============================================================================
def make_handler(app):
    data_dir = Path(station.DATA_DIR).resolve()
    labels_dir = (data_dir / "labels").resolve()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json", extra=None):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path, ctype):
            try:
                with open(path, "rb") as f:
                    self._send(200, f.read(), ctype)
            except OSError:
                self._send(404, "not found", "text/plain")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            p = u.path
            if p in ("/", "/index.html"):
                return self._file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            if p == "/logo.png":
                for name in ("logo.png", "logo.jpg"):
                    if (WEB_DIR / name).exists():
                        return self._file(WEB_DIR / name, "image/png" if name.endswith("png") else "image/jpeg")
                return self._send(404, "no logo", "text/plain")
            if p == "/api/state":
                day = (q.get("day") or [None])[0]
                return self._send(200, json.dumps(app.state(day)))
            if p == "/video.mjpg":
                return self._stream()
            if p == "/last.jpg":
                with app.lock:
                    jpg = app.last_jpg
                return self._send(200, jpg, "image/jpeg") if jpg else self._send(404, "none", "text/plain")
            if p == "/qr.png":
                text = (q.get("t") or [""])[0][:400]
                try:
                    m = qr_matrix(text)
                except Exception:
                    return self._send(404, "bad", "text/plain")
                m = cv2.copyMakeBorder(m, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
                m = cv2.resize(m, (m.shape[1] * 8, m.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
                ok, png = cv2.imencode(".png", m)
                return self._send(200, png.tobytes(), "image/png")
            if p == "/label.png":
                name = os.path.basename((q.get("f") or [""])[0])
                path = (labels_dir / name).resolve()
                if path.parent == labels_dir and path.suffix == ".png":
                    return self._file(path, "image/png")
                return self._send(404, "not found", "text/plain")
            if p == "/boximg.jpg":
                day, no = (q.get("day") or [""])[0], (q.get("no") or [""])[0]
                for b in app.worker.store.day_boxes(day):
                    if str(b["box_no"]) == no and b.get("image"):
                        det = b["image"].replace("_raw.jpg", "_det.jpg")
                        path = Path(det if os.path.exists(det) else b["image"]).resolve()
                        if data_dir in path.parents:
                            return self._file(path, "image/jpeg")
                return self._send(404, "not found", "text/plain")
            return self._send(404, "not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            p = urlparse(self.path).path
            acts = {
                "/api/print": (app.act_print_current, ()),
                "/api/print_box": (app.act_print_box, (body.get("day", ""), body.get("no", ""))),
                "/api/mode": (app.act_mode, (body.get("mode", "AUTO"),)),
                "/api/new_batch": (app.act_new_batch, ()),
                "/api/end_batch": (app.act_end_batch, ()),
                "/api/reset_count": (app.act_reset_count, ()),
                "/api/auto_print": (app.act_auto_print, (bool(body.get("on")),)),
                "/api/check_now": (app.act_check_now, ()),
                "/api/engineer": (app.act_engineer, ()),
                "/api/open_files": (app.open_csv_folder, ()),
            }
            if p not in acts:
                return self._send(404, json.dumps({"ok": False}))
            app.cmds.put(acts[p])
            return self._send(200, json.dumps({"ok": True}))

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = None
            max_w = int(app.wcfg.get("video_width", 1280))
            try:
                while app.worker.running:
                    frame = app.worker.get_display()
                    if frame is None or frame is last:
                        time.sleep(0.02)
                        continue
                    last = frame
                    h, w = frame.shape[:2]
                    if w > max_w:
                        frame = cv2.resize(frame, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if not ok:
                        continue
                    data = jpg.tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

    return H


def main():
    root = tk.Tk()
    app = WebApp(root)
    host, port = app.wcfg["host"], int(app.wcfg["port"])
    try:
        server = ThreadingHTTPServer((host, port), make_handler(app))
    except OSError as e:
        messagebox.showerror("Station", f"Port {port} is busy - is the station already running?\n\n{e}")
        os._exit(1)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Dashboard: http://localhost:{port}")
    if app.wcfg.get("open_browser", True):
        root.after(1500, lambda: webbrowser.open(f"http://localhost:{port}"))
    root.mainloop()


if __name__ == "__main__":
    main()