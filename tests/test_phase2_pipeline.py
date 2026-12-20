"""Phase 2 tests: LexicalTFIDFScorer, compressed RAG context, and KGQA runner."""

import tempfile
from pathlib import Path

from dcqw_rag.encoders import LexicalTFIDFScorer
from dcqw_rag.graph import DirectedKG, extract_query_subgraph
from dcqw_rag.operators import DCQWConfig
from dcqw_rag.rag_pipeline import build_compressed_context
from dcqw_rag.solvers import solve_krylov_resolvent


def test_lexical_scorer_directional_preference() -> None:
    scorer = LexicalTFIDFScorer().fit([
        "Who directed Inception and where was he born",
        "Inception directed by Christopher Nolan",
        "Christopher Nolan born in London",
    ])
    node_align, edge_scores = scorer.score_edges_and_nodes(
        "Where was Christopher Nolan born after directing Inception?",
        ["Inception", "Christopher_Nolan", "London", "Titanic"],
        [("Inception", "directed_by", "Christopher_Nolan"), ("Christopher_Nolan", "born_in", "London")],
    )
    assert node_align["Christopher_Nolan"] > node_align["Titanic"]
    fwd, bwd = edge_scores[("Christopher_Nolan", "born_in", "London")]
    assert fwd > bwd


def test_build_compressed_context_modes() -> None:
    kg = DirectedKG()
    kg.add_triples([
        ("Inception", "directed_by", "Christopher_Nolan"),
        ("Christopher_Nolan", "born_in", "London"),
        ("London", "capital_of", "United_Kingdom"),
    ])
    subg = extract_query_subgraph(kg, {"Inception": 1.0}, max_hops=4)
    scores = solve_krylov_resolvent(subg, DCQWConfig(omega=0.0, eta_0=0.2))

    compressed = build_compressed_context(subg, scores, top_k_nodes=4, max_triples=6, mode="compressed")
    raw = build_compressed_context(subg, scores, top_k_nodes=4, max_triples=6, mode="raw_triples")

    assert "Directed Reasoning Paths:" in compressed
    assert "[Hop 0]" in compressed
    assert "--[directed by]-->" in raw


def test_kaggle_runner_end_to_end_smoke() -> None:
    from experiments.kaggle_runner import run_benchmark

    kg = DirectedKG()
    kg.add_triples([
        ("Inception", "directed_by", "Christopher_Nolan"),
        ("Christopher_Nolan", "born_in", "London"),
        ("London", "capital_of", "United_Kingdom"),
        ("Inception", "stars", "Leonardo_DiCaprio"),
        ("Leonardo_DiCaprio", "acted_in", "Titanic"),
    ])
    queries = [
        {"question": "What country is the capital where the director of Inception was born?", "seeds": ["Inception"], "answers": ["United_Kingdom"]},
        {"question": "Which movie did the actor starring in Inception act in?", "seeds": ["Inception"], "answers": ["Titanic"]},
    ]
    scorer = LexicalTFIDFScorer().fit([q["question"] for q in queries] + kg.idx_to_node)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "res.json"
        payload = run_benchmark(kg, queries, scorer, max_hops=4, max_nodes=50, out_path=out_path)
        assert out_path.exists()
        assert payload["evaluated_queries"] == 2
        assert payload["summary"]["DCQW-Resolvent"]["r5"] == 1.0
