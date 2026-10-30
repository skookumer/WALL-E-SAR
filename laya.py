# laya_choice.py
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# resolves relative to this file, so it works from any working directory
DEFAULT_DIR = Path(__file__).resolve().parent / "models" / "laya-onnx"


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

    def choose(self, text, options, question="Which option fits best?", min_conf=0.0):
        """options: {label: description} (a plain list also works).
        Returns (choice, probability, all_probabilities); choice is None below min_conf."""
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
        return (best if probs[best] >= min_conf else None), probs[best], probs


if __name__ == "__main__":
    laya = Laya()
    print(laya.choose(
        "I was billed twice. Please refund the duplicate.",
        {"billing": "invoices, payments, refunds", "technical": "bugs, outages", "sales": "pricing"},
        question="Which team should handle this?",
    ))