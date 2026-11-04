# laya_choice.py
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# resolves relative to this file, so it works from any working directory
DEFAULT_DIR = Path(__file__).resolve().parent / "models" / "laya-onnx"

DECODE_QUESTION = "What does the operator want the robot to do?"
DIRECTION_QUESTION = "Which direction does the operator mean?"
MIN_CONF = 0.6                       # below this a message counts as unclear

COMMANDS = {
    "status":             "report your current status, speed, direction, and task",
    "return to base":     "return home to the starting point",
    "halt":               "stop and wait where you are",
    "resume":             "resume the original trajectory",
    "explore":            "move off the path in the given direction",
    "describe":           "describe what you see",
    "self destruct":      "self destruct",
    "shut down":          "shut down",
    "go":                 "go",
    "get coordinates":    "report the list of waypoint coordinates",
    "update coordinates": "replace the waypoint coordinates with a new list",
    "get landmarks":      "report the list of known landmarks",
    "update landmarks":   "replace the known landmarks with a new list",
    "none":               "unrelated or unclear message",      # catch-all, so noise has somewhere to land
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


# ---- parameter parsers --------------------------------------------------------------------

_LM_LEAD = re.compile(r"^\s*(?:please\s+)?(?:update|set|replace|change)\s+(?:the\s+)?(?:known\s+)?"
                      r"landmarks?\s*(?:to|with|as|:)?\s*")
_LM_ENTRY = re.compile(r"([a-z][a-z' -]*?)\s*(?:at|@|:|=)?\s*\(?\s*"
                       r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?")
_LM_FILLER = re.compile(r"^(?:and|then|also|plus|a|an|the|one|is|are)\s+")


def parse_landmarks(text):
    """'cup at 4.1, 2.0; door at 0, 7.5' ->
    [{'id': 'cup_1', 'label': 'cup', 'x': 4.1, 'y': 2.0}, {'id': 'door_1', ...}], or None if
    no 'label x, y' entry is found. Labels should be the detector's class names. There is
    deliberately no way to clear the list from a message: that is a programmatic call."""
    text = _LM_LEAD.sub("", text.strip().lower())
    out, count = [], {}
    for label, x, y in _LM_ENTRY.findall(text):
        label = label.strip(" -'")
        while True:                                   # drop leading filler words ("and door" -> "door")
            stripped = _LM_FILLER.sub("", label)
            if stripped == label:
                break
            label = stripped
        if not label:
            continue
        count[label] = count.get(label, 0) + 1
        out.append({"id": f"{label.replace(' ', '_')}_{count[label]}", "label": label,
                    "x": float(x), "y": float(y)})
    return out or None


_WAYPOINTS = {"param": "waypoints", "regex": r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
              "cast": lambda m: (float(m[0]), float(m[1])), "many": True}

FOLLOWUPS = {
    "explore": [
        {"param": "direction", "options": DIRECTIONS,
         "question": DIRECTION_QUESTION, "min_conf": 0.5},
        {"param": "distance_m", "regex": r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)\b",
         "cast": float, "required": False},
    ],
    "go": _WAYPOINTS,                                  # -> {"waypoints": [(x, y), ...]}
    "update coordinates": _WAYPOINTS,                  # same shape, JLINK.update_coordinates(waypoints)
    "update landmarks": {"param": "landmarks", "parser": parse_landmarks},   # JLINK.update_landmarks(landmarks)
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

        # fail at startup, not on the first message, if an option list no longer fits the model
        self._head(COMMANDS, DECODE_QUESTION)
        self._head(DIRECTIONS, DIRECTION_QUESTION)

    def _ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def _temperature(self, n):
        size = "2" if n <= 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11+"
        by_size = self.config["temperature_by_options"]
        return by_size.get(f"choice:{size}", self.config["temperature"][0])

    def _head(self, options, question):
        """Question and options as token ids, plus the position of each option's marker."""
        ids = [self.CLS] + self._ids("choice question: " + question) + [self.SEP]
        positions = []
        for label, desc in options.items():
            positions.append(len(ids))
            ids.append(self.MASK)
            ids += self._ids(f" {label}: {desc}")[:48]
        ids.append(self.SEP)
        limit = self.config["head_max_len"]
        if len(ids) > limit:
            raise ValueError(f"question plus options are {len(ids)} tokens, over the limit of {limit}; "
                             "shorten the descriptions or use fewer options")
        return ids, positions

    def choose(self, text, options, question="Which option fits best?", min_conf=0.0,
            shortcuts=None, followups=None, null_label="none"):
        """options: {label: description} (a plain list also works).
        shortcuts: {exact lowercase message: label}, answered without the model (for safety words).
        followups: {label: spec or [specs]}, extra parameters to extract when that label wins.
            spec = {"param", "options", "question", "min_conf", "required"}      -> a second choose() call
            spec = {"param", "regex", "cast", "many", "required"}                -> regex extraction
            spec = {"param", "parser", "required"}                               -> parser(lowercase text)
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

        ids, positions = self._head(options, question)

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
            elif "parser" in spec:                               # custom parser on the lowercase message
                val = spec["parser"](low)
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
        """Operator message -> (command, params). command is None when the message is unclear;
        params["reason"] then says why."""
        try:
            cmd, p, probs, params = self.choose(
                text, COMMANDS, question=DECODE_QUESTION, min_conf=MIN_CONF,
                shortcuts=SHORTCUTS, followups=FOLLOWUPS)
        except ValueError as e:                                  # option list too long for the model
            return None, {"reason": str(e)}
        return cmd, params


if __name__ == "__main__":
    # python laya_choice.py "explore northeast"      one or more messages
    # python laya_choice.py                          interactive; shows the top three guesses
    laya = Laya()

    def show(msg):
        cmd, p, probs, params = laya.choose(msg, COMMANDS, question=DECODE_QUESTION, min_conf=MIN_CONF,
                                            shortcuts=SHORTCUTS, followups=FOLLOWUPS)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        print(f"{msg!r} -> {cmd!r} {params}   top: " + ", ".join(f"{k} {v:.2f}" for k, v in top))

    if len(sys.argv) > 1:
        for m in sys.argv[1:]:
            show(m)
    else:
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line:
                show(line)