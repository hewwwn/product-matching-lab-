"""Unit tests for the rules that decide scores. Run: python3 -m pytest -q"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("OPENAI_API_KEY", "test")
import extract_lib as X
import match_llm as ml
from common import code_tokens, norm

def resp(obj): return {"out": obj if isinstance(obj, str) else json.dumps(obj)}
T = "gear head 2.4 ghz wireless optical nano mouse black mp2800blk"

def test_norm_keeps_only_alnum():
    assert norm("MP-2800 / BLK") == "mp2800blk"

def test_code_tokens_skip_sizes_and_keep_codes():
    toks = code_tokens("sony 16gb dsc-h70 camera 10x zoom")
    assert "dsch70" in toks and "16gb" not in toks

def test_checked_accepts_verbatim_evidence():
    o = resp({"model_number": {"value": "mp2800blk", "evidence": "nano mouse black mp2800blk"}})
    assert X.checked("model_number", o, T) == ("mp2800blk", "ok_verbatim")

def test_checked_marks_normalised_only_match():
    o = resp({"model_number": {"value": "MP-2800BLK", "evidence": "MP-2800BLK"}})
    assert X.checked("model_number", o, T) == ("MP-2800BLK", "ok_normalized")

def test_checked_rejects_evidence_not_in_title():
    o = resp({"model_number": {"value": "mx500", "evidence": "logitech mx500"}})
    assert X.checked("model_number", o, T) == (None, "span_rejected")

def test_checked_rejects_value_outside_evidence():
    o = resp({"model_number": {"value": "mp2800blk", "evidence": "nano mouse"}})
    assert X.checked("model_number", o, T) == (None, "span_rejected")

def test_checked_handles_bad_json_and_wrong_types():
    assert X.checked("model_number", resp("not json"), T) == (None, "parse_error")
    assert X.checked("model_number", resp("[1, 2]"), T) == (None, "parse_error")
    assert X.checked("model_number", resp({"model_number": "mp2800blk"}), T) == (None, "null")
    assert X.checked("model_number", resp({"model_number": {"value": 2800, "evidence": "2800"}}), T) == (None, "null")

def test_score_strict_vs_relaxed():
    title = "sony premium ex earbuds mdrex57lp blk"
    assert X.score("mdrex57lpblk", "mdrex57lp", title) == "correct"            # relaxed: suffix of <=3 chars allowed
    assert X.score("mdrex57lpblk", "mdrex57lp", title, strict=True) == "wrong"
    assert X.score(None, "mdrex57lp", title) == "missed"
    assert X.score(None, "zz999", title) == "correct_unknown"                   # label not in title -> unknown is right
    assert X.score("mdrex57lp", "zz999", title) == "extra"

def test_verdict_requires_json_boolean():
    assert ml.verdict(resp({"same": True})) is True
    assert ml.verdict(resp({"same": False})) is False
    assert ml.verdict(resp({"same": "false"})) is False
    assert ml.verdict(resp({"same": "true"})) is False
    assert ml.verdict(resp("garbage")) is False
