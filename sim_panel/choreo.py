"""A looping choreography: one keyframe (every joint angle, rad) per beat.

Stored as JSON: {"bpm": 180, "joints": [names], "keyframes": [[rad, ...], ...]}.
Only needs numpy, so a training task can import it for its reference motion.
"""

import json
import os

import numpy as np

DEFAULT_BPM = 180.0
BPM_RANGE = (20.0, 240.0)


class Choreo:
    def __init__(self, path, joints, ranges):
        self.path = path
        self.joints = list(joints)
        self.lo, self.hi = np.array(ranges, dtype=float).T
        self.bpm = DEFAULT_BPM
        self.keyframes = []
        self.unsaved = False
        if os.path.exists(path):
            self._load()

    def _load(self):
        with open(self.path) as f:
            d = json.load(f)
        if d["joints"] != self.joints:
            raise ValueError("its joints don't match the robot model's")
        frames = [np.array(k, dtype=float) for k in d["keyframes"]]
        if any(k.shape != self.lo.shape or not np.isfinite(k).all() for k in frames):
            raise ValueError(f"each keyframe needs {len(self.joints)} finite angles")
        self.keyframes = frames
        self.set_bpm(d["bpm"])
        self.unsaved = False

    def set_bpm(self, bpm):
        self.bpm = float(np.clip(bpm, *BPM_RANGE))
        self.unsaved = True

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        rows = ",\n    ".join(json.dumps([round(float(v), 4) for v in k]) for k in self.keyframes)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            f.write(f'{{\n  "bpm": {round(self.bpm, 1)},\n  "joints": {json.dumps(self.joints)},\n'
                    f'  "keyframes": [\n    {rows}\n  ]\n}}\n')
        os.replace(tmp, self.path)
        self.unsaved = False

    def sample(self, beat):
        """Joint angles at a (fractional) beat. Keyframe k is hit exactly at
        beat k, and the last one flows back into the first (Catmull-Rom)."""
        n = len(self.keyframes)
        i = int(np.floor(beat))
        u = beat - i
        a, b, c, d = (self.keyframes[(i + k) % n] for k in (-1, 0, 1, 2))
        q = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2
                   + (3 * b - a - 3 * c + d) * u**3)
        return np.clip(q, self.lo, self.hi)  # the spline can overshoot a limit
