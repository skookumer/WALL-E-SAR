# laya_choice.py
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
import re

# resolves relative to this file, so it works from any working directory
DEFAULT_DIR = Path(__file__).resolve().parent / "models" / "laya-onnx"

COMMANDS = {
    "status":         "report your current status, speed, direction, and task",
    "return to base": "return home to the starting point",
    "halt":           "stop and wait where you are",
    "resume":         "resume the original trajectory",
    "explore":        "move off the path in the given direction",
    "describe":       "describe what you see",
    "self destruct":  "self destruct",
    "shut down":      "shut down",
    "go":             "go",
    "none":           "unrelated or unclear message",      # catch-all, so noise has somewhere to land
}
DIRECTIONS = {
    "north":     "straight north",
    "northeast": "diagonally north and east",
    "east":      "straight east",
    "southeast": "diagonally south and east",
    "south":     "straight south",
    "southwest": "diagonally south and west",
    "west":      "straight west",
    "northwest": "diagonally north and west",
}

SHORTCUTS = {"halt": "halt", "stop": "halt", "rtb": "return to base",
             "resume": "resume", "status": "status"}

FOLLOWUPS = {
    "explore": [
        {"param": "direction", "options": DIRECTIONS,
         "question": "Which direction does the operator mean?", "min_conf": 0.5},
        {"param": "distance_m", "regex": r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b",
         "cast": float, "required": False},
    ],
    "go": {"param": "waypoints", "regex": r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
           "cast": lambda m: (float(m[0]), float(m[1])), "many": True},
}

class Laya:
    def __init__(self, model_dir=DEFAULT_DIR, threads=None):
        model_dir = Path(model_dir)
        self.config = json.load(open(model_dir / "rl_agent_config.json"))
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer" / "tokenizer.json"))

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads        # e.g. 2 on the Pi, to leave cores free
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])

        self.CLS = self.tok.token_to_id("[CLS]")
        self.SEP = self.tok.token_to_id("[SEP]")
        self.MASK = self.tok.token_to_id("[MASK]")

    def _ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def _temperature(self, n):
        size = "2" if n <= 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11+"
        by_size = self.config["temperature_by_options"]
        return by_size.get(f"choice:{size}", self.config["temperature"][0])

    def choose(self, text, options, question="Which option fits best?", min_conf=0.0,
            shortcuts=None, followups=None, null_label="none"):
        """options: {label: description} (a plain list also works).
        shortcuts: {exact lowercase message: label}, answered without the model (for safety words).
        followups: {label: spec or [specs]}, extra parameters to extract when that label wins.
            spec = {"param", "options", "question", "min_conf", "required"}      -> a second choose() call
            spec = {"param", "regex", "cast", "many", "required"}                -> regex extraction
        Returns (choice, probability, all_probabilities, params).
        choice is None if confidence is below min_conf, if null_label won, or if a required
        parameter is missing (params["reason"] says which)."""
        low = text.strip().lower()
        if shortcuts and low in shortcuts:
            label = shortcuts[low]
            return label, 1.0, {label: 1.0}, {}

        if not isinstance(options, dict):
            options = {o: o for o in options}
        labels = list(options)
        n = len(labels)

        ids = [self.CLS] + self._ids("choice question: " + question) + [self.SEP]
        positions = []
        for label, desc in options.items():
            positions.append(len(ids))
            ids.append(self.MASK)
            ids += self._ids(f" {label}: {desc}")[:48]
        ids.append(self.SEP)
        if len(ids) > self.config["head_max_len"]:
            raise ValueError("question plus options are too long; shorten them or use fewer options")

        room = max(self.config["max_len"] - len(ids) - 1, 0)
        ids += self._ids(text)[:room]
        ids.append(self.SEP)

        logits = self.session.run(None, {
            "input_ids":      np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "marker_pos":     np.array([positions], dtype=np.int64),
            "marker_mask":    np.ones((1, n), dtype=bool),
            "qtype":          np.array([0], dtype=np.int64),     # 0 = choice
        })[0]

        scores = logits[0, :n] / self._temperature(n)
        scores -= scores.max()
        p = np.exp(scores)
        p /= p.sum()
        probs = dict(zip(labels, map(float, p)))
        best = labels[int(p.argmax())]

        if probs[best] < min_conf or best == null_label:
            return None, probs[best], probs, {"reason": "unclear"}

        # ---- parameters for the winning label ----
        params = {}
        specs = (followups or {}).get(best, [])
        if isinstance(specs, dict):
            specs = [specs]
        for spec in specs:
            name = spec["param"]
            if "options" in spec:                                # a second, smaller question
                val, _, _, _ = self.choose(text, spec["options"],
                                        spec.get("question", "Which one does the operator mean?"),
                                        spec.get("min_conf", 0.5))
            else:                                                # regex on the raw message
                cast = spec.get("cast", lambda v: v)
                vals = [cast(f) for f in re.findall(spec["regex"], low)]
                val = (vals if spec.get("many") else vals[0]) if vals else None
            if val is None:
                if spec.get("required", True):
                    return None, probs[best], probs, {"reason": f"no {name}"}
                continue
            params[name] = val

        return best, probs[best], probs, params

    def decode(self, text):
        cmd, p, probs, params = self.choose(
            text, COMMANDS, question="What does the operator want the robot to do?", min_conf=0.6,
            shortcuts=SHORTCUTS, followups=FOLLOWUPS)
        return cmd, params


if __name__ == "__main__":
    laya = Laya()
    print(laya.choose(
        "I was billed twice. Please refund the duplicate.",
        {"billing": "invoices, payments, refunds", "technical": "bugs, outages", "sales": "pricing"},
        question="Which team should handle this?",
    ))