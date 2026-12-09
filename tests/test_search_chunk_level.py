import pytest

from nasa_ntrs_rag.app import doc_search_lexical

TEST_QUERIES = [
    ("Is the Morse-Lyapunov controller fuel optimal", ("20250003112-9",)),
    ("What are the parameters of TIRS-2", ("20210012997-0",)),
    ("What class receivers are DORIS satellites equipped with", ("20230014981-17",)),
    ("What is a Luby transform", ("20230007643-3", "20230007643-4", "20230007643-9")),
    (
        "What is the best performing centrality measure of node clusters",
        ("20240014692-0", "20240014692-1"),
    ),
    ("Where is the DSS-25 station located", ("20230010185-5", "20230010185-10")),
    (
        "What is the role of polyvinyl alcohol in Bi electroplating",
        ("20260002377-1", "20260002377-2"),
    ),
]


@pytest.mark.parametrize("query, chunk_ids", TEST_QUERIES)
def test_lexical_search_k1(test_index, query, chunk_ids):
    results, scores = doc_search_lexical(test_index, query, k=1)
    for i in range(results.shape[1]):
        result_chunk = results[0, i]
        assert result_chunk["chunk_id"] == chunk_ids[i]
    pass
