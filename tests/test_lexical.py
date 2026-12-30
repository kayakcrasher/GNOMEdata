import json
from pathlib import Path

import pytest

from app import knowledge
from app.rag.lexical import bm25, expand, fuse, stem, tokens

BENCHMARK = json.loads(
    (Path(__file__).parent / "data" / "retrieval_benchmark.json").read_text()
)


@pytest.mark.parametrize("words", [
    ("roof", "roofs", "roofing"),
    ("cost", "costs"),
    ("install", "installs", "installation", "installations"),
    ("inspect", "inspections"),
    ("shingle", "shingles"),
    ("drip", "dripping"),
    ("schedule", "scheduled"),
])
def test_word_families_share_a_stem(words):
    assert len({stem(word) for word in words}) == 1


def test_tokens_drop_stopwords():
    assert tokens("Do you install the roofs?") == ["install", "roof"]


def test_synonyms_widen_query_at_lower_weight():
    weights = expand("guarantee")
    assert weights[stem("guarantee")] == 1.0
    assert 0 < weights["warranty"] < 1.0


def test_bm25_prefers_rare_words():
    docs = ["metal roofing prices", "metal roofing installs and repairs"]
    scores = bm25("install metal roof", docs)
    assert scores[1] > scores[0]
    assert bm25("gutters", docs) == [0.0, 0.0]


def test_fuse_rewards_agreement():
    assert fuse([["a", "b", "c"], ["b", "a", "d"]])[:2] == ["a", "b"]
    assert fuse([["x"], ["y", "x"]])[0] == "x"


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    data_dir = str(tmp_path_factory.mktemp("bench"))
    for name, text in BENCHMARK["documents"].items():
        knowledge.ingest("bench", name, text, None, data_dir)
    return data_dir


def top_hits(collection, split):
    hits = 0
    for question, expected in BENCHMARK[split]:
        evidence = knowledge.query(question, "bench", data_dir=collection)["evidence"]
        hits += bool(evidence) and evidence[0]["source_name"] == expected
    return hits


def test_benchmark_dev_set(collection):
    # Tuned against this set; baseline before BM25 was 4/10.
    assert top_hits(collection, "dev") >= 9


def test_benchmark_held_out_set(collection):
    # Written before the change and not tuned against; baseline was 6/8.
    assert top_hits(collection, "held_out") >= 7
