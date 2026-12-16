import json
import sqlite3
from pathlib import Path

import bm25s
import httpx
import pytest


def create_database(conn: sqlite3.Connection) -> None:
    """Create a blank database for document metadata"""
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS articles_status (
        id INTEGER PRIMARY KEY,
        status TEXT NOT NULL,
        url TEXT NOT NULL,
        filename TEXT NOT NULL,
        title TEXT
        );
    """)
    return


@pytest.fixture
def test_index() -> bm25s.BM25:
    test_retriever = bm25s.BM25.load(Path("ntrs_index"), load_corpus=True)
    return test_retriever


@pytest.fixture
def test_queries() -> list:
    return [
        ("Is the Morse-Lyapunov controller fuel optimal", 20250003112),
        ("What are the parameters of TIRS-2", 20210012997),
        ("What class receivers are DORIS satellites equipped with", 20230014981),
        ("What is a Luby transform", 20230007643),
        ("What is the best performing centrality measure of node clusters", 20240014692),
        ("Where is the DSS-25 station located", 20230010185),
        ("What is the role of polyvinyl alcohol in Bi electroplating", 20260002377),
    ]


# TODO: Replace this with a factory that returns variations of the expected response
@pytest.fixture
def mock_metadata_client():
    """Fixture to return the expected JSON response. NOTE: This will be replaced by a fixture factory"""
    # Reading saved response body JSON from file
    response_path = Path(__file__).parent / "fixtures" / "ntrs_metadata_response.json"
    response_json = None
    with open(response_path, encoding="utf-8") as file:
        response_json = json.load(file)

    # Creating request handler and mock transport with body
    def handle_request(request: httpx.Request):

        # If headers are needed in the future, they can go here
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            json=response_json
        )

    mock_transport = httpx.MockTransport(handle_request)

    with httpx.Client(transport=mock_transport) as mock_client:
        yield mock_client


@pytest.fixture
def mock_metadata_client_factory():
    """Return one of a collection of test JSON responses"""
    def _create_client(filename: str):

        response_path = Path(__file__).parent / "fixtures" / filename

        with open(response_path, encoding="utf-8") as file:
            response_json = json.load(file)

        def handle_request(request: httpx.Request):

            return httpx.Response(
                status_code=200,
                headers={"content-type": "application/json"},
                json=response_json
            )
        
        return httpx.Client(
            transport=httpx.MockTransport(handle_request)
        )

    return _create_client


@pytest.fixture
def mock_conn():
    """Fixture for in-memory database for article download status"""
    mock_conn = sqlite3.connect(":memory:")
    create_database(mock_conn)

    yield mock_conn

    mock_conn.close()
