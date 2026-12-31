"""The classifier's tokenizer and ONNX plumbing, with a tiny tokenizer and a stand-in session (no download)."""

import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from tuuf_scan.ml import MAX_TOKENS, OnnxClassifier, load_tokenizer  # noqa: E402


def _write_tokenizer(folder):
    # Padding and a short truncation are saved in the file: both must be overridden.
    special = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    spec = {
        "version": "1.0",
        "truncation": {"direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0},
        "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": None, "pad_id": 0,
                    "pad_type_id": 0, "pad_token": "[PAD]"},
        "added_tokens": [{"id": 0, "content": "[PAD]", **special}],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"[PAD]": 0, "[UNK]": 1, "hello": 2, "attack": 3},
                  "unk_token": "[UNK]"},
    }
    path = folder / "tokenizer.json"
    path.write_text(json.dumps(spec), "utf-8")
    return path


def test_load_tokenizer_truncates_and_does_not_pad(tmp_path):
    tok = load_tokenizer(_write_tokenizer(tmp_path))
    short, middle, long = tok.encode_batch(["hello", "hello attack " * 3, "hello " * (MAX_TOKENS + 50)])
    assert list(short.ids) == [2]
    assert list(middle.ids) == [2, 3] * 3
    assert len(long.ids) == MAX_TOKENS


def test_classifier_scores_through_the_tokenizer(tmp_path, monkeypatch):
    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _outputs, feed):
            assert feed["input_ids"].shape == feed["attention_mask"].shape
            hit = (feed["input_ids"] == 3).any(axis=1)
            return [np.where(hit[:, None], [[0.0, 5.0]], [[5.0, 0.0]])]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    _write_tokenizer(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"id2label": {"0": "SAFE", "1": "INJECTION"}}), "utf-8")
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model.onnx").write_bytes(b"")
    clean, attack, empty = OnnxClassifier(tmp_path).score(["hello hello", "hello attack", ""])
    assert clean.score < 0.1 and attack.score > 0.9 and empty.score == 0.0
