#!/usr/bin/env python3
"""Tk control panel for sim.py. Reads JSON state on stdin, writes JSON commands
on stdout. Not meant to be run by hand."""

import json
import math
import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk

DEG = 180.0 / math.pi


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


class SliderRow:
    """Label | ttk.Scale | value. Calls on_change(value) only for user moves:
    programmatic updates go through the variable, which doesn't fire -command."""

    def __init__(self, parent, row, label, lo, hi, fmt, on_change, length=220):
        self.fmt = fmt
        self.var = tk.DoubleVar(value=0.0)
        ttk.Label(parent, text=label, width=14, anchor="w").grid(row=row, column=0, sticky="w")
        self.scale = ttk.Scale(parent, from_=lo, to=hi, variable=self.var, length=length,
                               command=lambda v: on_change(float(v)))
        self.scale.grid(row=row, column=1, sticky="ew", padx=4)
        self.value = ttk.Label(parent, width=9, anchor="e")
        self.value.grid(row=row, column=2, sticky="e")
        self.show(0.0)

    def show(self, text_value):
        self.value.config(text=self.fmt(text_value))

    def set(self, v):
        self.var.set(v)


class App:
    def __init__(self, root, info):
        self.root = root
        self.info = info
        root.title("Microduck control")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        top = ttk.Frame(root, padding=8)
        top.pack(fill="both", expand=True)

        self.status = ttk.Label(top, text="…", font=("TkDefaultFont", 13, "bold"))
        self.status.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        left = ttk.Frame(top)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        right = ttk.Frame(top)
        right.grid(row=1, column=1, sticky="nsew")

        self._build_duck(left)
        self._build_motors(right)

    # ------------------------------------------------------------- duck side
    def _build_duck(self, f):
        mode = ttk.LabelFrame(f, text="Mode", padding=6)
        mode.pack(fill="x")
        self.mode_var = tk.StringVar(value="policy")
        ttk.Radiobutton(mode, text="Policy (duck walks)", value="policy", variable=self.mode_var,
                        command=lambda: send({"type": "mode", "mode": "policy"})).pack(side="left")
        ttk.Radiobutton(mode, text="Motors (sliders)", value="motors", variable=self.mode_var,
                        command=lambda: send({"type": "mode", "mode": "motors"})).pack(side="left", padx=8)

        acts = ttk.LabelFrame(f, text="Actions", padding=6)
        acts.pack(fill="x", pady=6)
        self.sit_btn = ttk.Button(acts, text="Sit", command=lambda: send({"type": "sit"}))
        buttons = [
            self.sit_btn,
            ttk.Button(acts, text="Ground pick", command=lambda: send({"type": "ground_pick"})),
            ttk.Button(acts, text="Roulade", command=lambda: send({"type": "roulade"})),
            ttk.Button(acts, text="Kick left", command=lambda: send({"type": "kick_left"})),
            ttk.Button(acts, text="Kick right", command=lambda: send({"type": "kick_right"})),
            ttk.Button(acts, text="Push", command=lambda: send({"type": "push"})),
        ]
        for k, b in enumerate(buttons):
            b.grid(row=k // 3, column=k % 3, sticky="ew", padx=2, pady=2)
        ttk.Button(acts, text="Reset", command=self.reset).grid(row=2, column=0, columnspan=3,
                                                                sticky="ew", padx=2, pady=2)
        for c in range(3):
            acts.columnconfigure(c, weight=1)

        # Velocity
        vel = ttk.LabelFrame(f, text="Walk", padding=6)
        vel.pack(fill="x")
        vmax = self.info["vel_max"]
        self.vel = [0.0, 0.0, 0.0]
        self.vel_rows = []
        for k, (name, unit) in enumerate([("forward", "m/s"), ("sideways", "m/s"), ("turn", "rad/s")]):
            # Sliders run left→right; for sideways/turn "left" is positive.
            sign = 1 if k == 0 else -1
            row = SliderRow(vel, k, name, -vmax[k], vmax[k],
                            lambda v, u=unit: f"{v:+.2f} {u}",
                            lambda v, k=k, s=sign: self._vel(k, s * v))
            row.sign = sign
            self.vel_rows.append(row)
        ttk.Button(vel, text="Stop", command=self.stop).grid(row=3, column=0, columnspan=3,
                                                              sticky="ew", pady=(4, 0))

        # Head
        head = ttk.LabelFrame(f, text="Head (command to the policy)", padding=6)
        head.pack(fill="x", pady=6)
        hmax = self.info["head_max"]
        self.head = [0.0] * 4
        self.head_rows = [
            SliderRow(head, k, name, -hmax[k], hmax[k], lambda v: f"{v * DEG:+.0f}°",
                      lambda v, k=k: self._vec("head", self.head, k, v))
            for k, name in enumerate(["neck pitch", "head pitch", "head yaw", "head roll"])
        ]

        # Body
        body = ttk.LabelFrame(f, text="Body pose (while standing)", padding=6)
        body.pack(fill="x")
        bmax = self.info["body_max"]
        self.body = [0.0] * 6
        self.body_rows = []
        for k, name in enumerate(["x", "y", "height", "roll", "pitch", "yaw"]):
            fmt = (lambda v: f"{v * 1000:+.0f} mm") if k < 3 else (lambda v: f"{v * DEG:+.0f}°")
            self.body_rows.append(SliderRow(body, k, name, -bmax[k], bmax[k], fmt,
                                            lambda v, k=k: self._vec("body", self.body, k, v)))

    def _vel(self, k, v):
        self.vel[k] = round(v, 3)
        self.vel_rows[k].show(self.vel[k])
        send({"type": "vel", "v": self.vel})

    def _vec(self, kind, arr, k, v):
        arr[k] = round(v, 4)
        (self.head_rows if kind == "head" else self.body_rows)[k].show(arr[k])
        send({"type": kind, "v": arr})

    def stop(self):
        self.vel = [0.0, 0.0, 0.0]
        for r in self.vel_rows:
            r.set(0.0)
            r.show(0.0)
        send({"type": "vel", "v": self.vel})

    def reset(self):
        self.stop()
        for rows, arr, kind in ((self.head_rows, self.head, "head"), (self.body_rows, self.body, "body")):
            for k, r in enumerate(rows):
                arr[k] = 0.0
                r.set(0.0)
                r.show(0.0)
            send({"type": kind, "v": arr})
        send({"type": "reset"})

    # ----------------------------------------------------------- motors side
    def _build_motors(self, f):
        box = ttk.LabelFrame(f, text="Motors — one slider per servo, full joint range", padding=6)
        box.pack(fill="both", expand=True)
        self.motor_rows = []
        self.motor_vals = []
        for i, (name, (lo, hi)) in enumerate(zip(self.info["joints"], self.info["ranges"])):
            ttk.Label(box, text=name.replace("_", " "), width=15, anchor="w").grid(row=i, column=0, sticky="w")
            ttk.Label(box, text=f"{lo * DEG:.0f}°", width=5, anchor="e",
                      foreground="#888").grid(row=i, column=1)
            var = tk.DoubleVar(value=0.0)
            s = ttk.Scale(box, from_=lo, to=hi, variable=var, length=260,
                          command=lambda v, i=i: send({"type": "motor", "i": i, "q": float(v)}))
            s.grid(row=i, column=2, padx=4, pady=1, sticky="ew")
            ttk.Label(box, text=f"{hi * DEG:.0f}°", width=5, anchor="w",
                      foreground="#888").grid(row=i, column=3)
            val = ttk.Label(box, width=7, anchor="e")
            val.grid(row=i, column=4)
            ttk.Button(box, text="↔", width=2,
                       command=lambda i=i: send({"type": "sweep", "i": i, "all": False})
                       ).grid(row=i, column=5, padx=(4, 0))
            self.motor_rows.append((var, s))
            self.motor_vals.append(val)
        box.columnconfigure(2, weight=1)

        bar = ttk.Frame(f, padding=(0, 6))
        bar.pack(fill="x")
        self.hang_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Hang in air", variable=self.hang_var,
                        command=lambda: send({"type": "hang", "on": self.hang_var.get()})).pack(side="left")
        ttk.Button(bar, text="Sweep all joints",
                   command=lambda: send({"type": "sweep", "i": 0, "all": True})).pack(side="left", padx=6)
        ttk.Button(bar, text="Default pose",
                   command=lambda: send({"type": "default_pose"})).pack(side="left")
        ttk.Label(f, foreground="#888", wraplength=480, justify="left",
                  text="Dragging a motor slider pauses the policy and drives that servo directly. "
                       "↔ sweeps one joint default → max → min → default. "
                       "Pick Policy mode to put the duck back on its feet.").pack(fill="x")

    # ----------------------------------------------------------------- state
    def apply_state(self, s):
        self.mode_var.set(s["mode"])
        what = "MOTORS" if s["mode"] == "motors" else s["policy"]
        extra = f"  ·  sweeping {self.info['joints'][s['sweep']]}" if s["sweep"] is not None else ""
        self.status.config(text=f"{what}  ·  trunk {s['z'] * 1000:.0f} mm  ·  t {s['t']:.1f} s{extra}")
        self.sit_btn.config(text="Stand up" if s["sit"] else "Sit")
        if self.hang_var.get() != s["hang"]:
            self.hang_var.set(s["hang"])
        # In policy mode the sliders mirror the joints; in motors mode they show
        # the targets (moving by themselves during a sweep).
        show = s["q"] if s["mode"] == "policy" else s["target"]
        for i, (var, _s) in enumerate(self.motor_rows):
            if s["mode"] == "policy" or s["sweep"] is not None:
                var.set(show[i])
            self.motor_vals[i].config(text=f"{s['q'][i] * DEG:+.0f}°")

    def on_close(self):
        send({"type": "quit"})
        self.root.destroy()


def main():
    inbox = queue.Queue()

    def reader():
        for line in sys.stdin:
            try:
                inbox.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        inbox.put(None)  # sim gone

    threading.Thread(target=reader, daemon=True).start()
    info = inbox.get()
    if info is None:
        return
    root = tk.Tk()
    app = App(root, info)

    def poll():
        latest = None
        while True:
            try:
                msg = inbox.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                root.destroy()
                return
            latest = msg
        if latest is not None and latest.get("type") == "state":
            app.apply_state(latest)
        root.after(30, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
