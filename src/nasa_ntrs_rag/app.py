import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple, TypedDict
from urllib.parse import urlparse

import bm25s
import httpx
import numpy as np
import pymupdf
import pymupdf4llm

DEBUG_LOG_FILENAME = Path("debug.log")
DOWNLOAD_DB_PATH = Path("articles.db")
DOWNLOAD_PATH = Path("pdf")
INDEX_PATH = Path("ntrs_index")
NTRS_URL = "https://ntrs.nasa.gov"
NTRS_PUBSEARCH_URL = "https://ntrs.nasa.gov/api/pubspace/search"
DOWNLOAD_DB_SCHEMA = """
    CREATE TABLE IF NOT EXISTS articles_status (
        id INTEGER PRIMARY KEY,
        status TEXT NOT NULL,
        url TEXT NOT NULL,
        filename TEXT NOT NULL,
        title TEXT
        );
    """
METADATA_REQ_PARAMS = {
    "subjectCategory": ["Space Communications, Spacecraft Communications, Command and Tracking"]
}
TEST_QUERIES = [
    "Is the Morse-Lyapunov controller fuel optimal",
    "What are the parameters of TIRS-2",
    "What class receivers are DORIS satellites equipped with",
    "What is a Luby transform",
    "What is the best performing centrality measure of node clusters",
    "Where is the DSS-25 station located",
    "What is the role of polyvinyl alcohol in Bi electroplating",
]
URL_FIELDS = ["", "api", "citations", "downloads"]
K = 3


class Chunk(TypedDict):
    """Class to use a TypedDict to store chunk data."""

    chunk_id: str
    document_id: int
    page_number: int
    title: str | None
    url: str
    text: str


class Publication(NamedTuple):
    """Class to use a NamedTuple to store publication metadata"""

    id: int
    url: str
    filename: str
    title: str | None


logger = logging.getLogger(__name__)


def init_download_db() -> None:
    """Initialize the article database."""
    with closing(sqlite3.connect(DOWNLOAD_DB_PATH)) as conn:
        with conn:
            cursor = conn.cursor()
            cursor.execute(DOWNLOAD_DB_SCHEMA)
            logger.info("Downloads database initialized")


def get_metadata(client: httpx.Client, conn: sqlite3.Connection) -> None:
    """Pulls and parses the metadata to build list of publications to download"""
    logger.info("File ingestion - downloading file metadata")
    pub_list = fetch_metadata(client)
    rows = [row for pub in pub_list if (row := parse_publication(pub))]

    with conn:
        cursor = conn.executemany(
            """
            INSERT INTO articles_status (id, status, url, filename, title)
            VALUES (?, 'pending', ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
            """,
            rows,
        )

    logger.info(
        "File ingestion - inserted metadata for %i files, skipped %i files in the response",
        cursor.rowcount,
        len(rows) - cursor.rowcount,
    )


def fetch_metadata(client: httpx.Client) -> list[dict]:
    """Pull the metadata for all publications matching the subject matter from the NTRS endpoint"""
    try:
        response = client.post(NTRS_PUBSEARCH_URL, json=METADATA_REQ_PARAMS)
        response.raise_for_status()

        # Validate JSON from NTRS metadata service here
        try:
            metadata_payload = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Service metadata request failed - metadata response is invalid JSON"
            ) from exc

        if not isinstance(metadata_payload, dict):
            raise RuntimeError(
                "Service metadata request failed - metadata response of incorrect type"
            )

        if "results" not in metadata_payload or not isinstance(
            metadata_payload.get("results"), list
        ):
            raise RuntimeError(
                "Service metadata request failed - metadata response missing valid results list"
            )

        # Parse results if valid JSON is received
        pub_list = metadata_payload["results"]
        logger.info("Service  metadata response received, %i articles found", len(pub_list))

        return pub_list

    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            "Service metadata request failed - HTTP error when requesting metadata"
        ) from exc


def parse_publication(pub: dict) -> Publication | None:
    """Parse the fields for a publication"""
    if not isinstance(pub, dict):
        logger.error("Document metadata parsing failed - document metadata is invalid JSON")
        return None

    # Check that article has valid article ID.
    metadata_id = pub.get("id")

    if not isinstance(metadata_id, (str, int)) or isinstance(metadata_id, (bool, float)):
        logger.error("Document metadata parsing failed - document id has invalid type")
        return None

    try:
        article_id = int(metadata_id)
    except ValueError:
        logger.error(
            "Document metadata parsing failed - document ID in metadata cannot be converted to integer. Value = %r",
            pub["id"],
        )
        return None

    if article_id <= 0:
        logger.error("Document metadata parsing failed - document ID must be positive")
        return None

    # Confirm that article has downloads and that download list is not empty
    download_list = pub.get("downloads")

    if not isinstance(download_list, list) or not download_list:
        logger.error(
            "Document metadata parsing failed - document %i has empty or invalid download metadata",
            article_id,
        )
        return None

    # Validate the list of downloads returned by the service
    if not download_list[0] or not isinstance(download_list[0], dict):
        logger.error(
            "Document metadata parsing failed - document %i has invalid downloads list", article_id
        )
        return None

    entry_links = download_list[0].get("links")

    if not isinstance(entry_links, dict):
        logger.error(
            "Document metadata parsing failed - document %i has invalid download links list",
            article_id,
        )
        return None

    # Validate URL returned by the service
    entry_pdf_url = entry_links.get("pdf")

    # Check that URL is not None and is type string
    if entry_pdf_url and isinstance(entry_pdf_url, str):
        url_path = urlparse(entry_pdf_url).path
        logger.info("Document %s metadata parsed - URL path: %s", article_id, url_path)
    else:
        logger.error(
            "Document metadata parsing failed - document %i has empty or invalid PDF URL",
            article_id,
        )
        return None

    url_split = url_path.split("/")

    # Check that URL is correct relative path and file extension
    # if not entry_pdf_url.strip() or not url_path.startswith(f"/api/citations/{article_id}") or not url_path.endswith(".pdf"):
    if (
        not entry_pdf_url.strip()
        or url_split[1] != URL_FIELDS[1]
        or url_split[2] != URL_FIELDS[2]
        or url_split[4] != URL_FIELDS[3]
        or not url_path.endswith(".pdf")
    ):
        logger.error(
            "Document metadata parsing failed - document %i has invalid PDF URL", article_id
        )
        return None

    filename = f"{article_id}.pdf"

    # Check that the local filename is not None
    if not filename:
        logger.error(
            "Document metadata parsing failed - document %i has empty or invalid PDF URL",
            article_id,
        )
        return None

    # Check the title, set to None if no valid text found
    title = pub.get("title")

    if not isinstance(title, str) or not title.strip():
        title = None
        logger.info(
            "Document metadata parsing failed - document %i has empty or invalid title text",
            article_id,
        )

    # Return publication data as NamedTuple after confirming non-empty values
    if article_id and entry_pdf_url and filename:
        return Publication(article_id, entry_pdf_url, filename, title)
    else:
        return None


def download_files(client: httpx.Client, conn: sqlite3.Connection) -> None:
    """Read list of all files undownloaded files and download them."""
    logger.info("File ingestion - beginning file downloads")
    docs = conn.execute(
        "SELECT id, status, url, filename, title FROM articles_status WHERE status != ?",
        ("downloaded",),
    ).fetchall()

    download_count = 0
    failed_count = 0
    for article_id, status, url, filename, _title in docs:
        ok = download_pdf(client, article_id, url, filename)
        if ok:
            status = "downloaded"
            download_count += 1
        else:
            status = "failed"
            failed_count += 1

        with conn:
            conn.execute("UPDATE articles_status SET status = ? WHERE id = ?", (status, article_id))

    logger.info("File ingestion - downloading files complete")
    logger.info(
        "%i total files. Downloaded %i files, failed to download %i files",
        download_count + failed_count,
        download_count,
        failed_count,
    )


def download_pdf(client: httpx.Client, article_id: int, url: str, filename: str) -> bool:
    """Take article ID, url, and filename and download the PDF, update the status in the database."""
    logger.info("File ingestion - downloading file %i", article_id)

    try:
        response = client.get(f"{NTRS_URL}{url}", follow_redirects=True)
        response.raise_for_status()

        download_filepath = DOWNLOAD_PATH / filename

        # Write file
        with download_filepath.open("wb") as file:
            file.write(response.content)

        # Read header to verify PDF file type
        with download_filepath.open("rb") as file:
            header = file.read(16)

            if header.startswith(b"%PDF-"):
                logger.info("File ingestion - file ID: %i downloaded", article_id)
            else:
                logger.exception(
                    "File ingestion - article %i file is not file type PDF", article_id
                )
                return False

    except httpx.HTTPStatusError as exc:
        logger.exception(
            "File ingestion - PDF download failed for article %i. HTTP status %s when downloading file",
            article_id,
            exc.response.status_code,
        )
        return False

    except httpx.RequestError:
        logger.exception(
            "File ingestion - PDF download failed for article %i due to request error", article_id
        )
        return False

    except OSError:
        logger.exception(
            "File ingestion - PDF download failed. System error when downloading %i", article_id
        )
        return False

    return True


def extract_pdfs(cursor: sqlite3.Cursor) -> list[Chunk]:
    """Create list of downloaded PDFs from the database, extract text from each."""
    # Add extraction metrics here to track performance
    combined_chunks: list[Chunk] = []
    attempted_doc_count = 0
    extracted_count = 0
    empty_doc_count = 0
    failed_count = 0
    total_chunk_count = 0

    # Pull list of all documents where the PDF has been downloaded
    cursor.execute(
        "SELECT id, status, url, filename, title FROM articles_status WHERE status = ?",
        ("downloaded",),
    )
    saved_docs = cursor.fetchall()
    logger.info("Text chunking - attempting to chunk %i PDFs", len(saved_docs))

    # Individual document extraction
    for document in saved_docs:
        attempted_doc_count += 1

        # Read PDF file and pull available chunks
        try:
            filepath = DOWNLOAD_PATH / document[3]
            raw_chunks = pymupdf4llm.to_markdown(filepath, page_chunks=True, use_ocr=False)

            logger.info("Text chunking - extracting chunks from document ID: %i", document[0])
        except OSError:
            failed_count += 1
            logger.exception("Text extraction failed - unable to access document %i", document[0])
            continue
        except pymupdf.FileNotFoundError:
            failed_count += 1
            logger.exception("Text extraction failed - unable to find document %i", document[0])
            continue
        except pymupdf.EmptyFileError:
            failed_count += 1
            logger.exception("Text extraction failed - document %i is empty", document[0])
            continue
        except pymupdf.FileDataError:
            failed_count += 1
            logger.exception("Text extraction failed - unable to read document %i", document[0])
            continue
        except TypeError:
            failed_count += 1
            logger.exception(
                "Text extraction failed - unable to read document %i, it could be encrypted",
                document[0],
            )
            continue
        except Exception:
            failed_count += 1
            logger.exception(
                "Text extraction failed - unexpected exception while reading document %i",
                document[0],
            )
            continue

        # Validate if raw chunks are not empty and valid list
        if not raw_chunks or not isinstance(raw_chunks, list):
            empty_doc_count += 1
            logger.error(
                "Text extraction failed - no valid chunks returned for document %i", document[0]
            )
            continue

        document_chunks = []
        for chunk_number, chunk in enumerate(raw_chunks):
            # Additional chunk validation logic goes here
            raw_chunk_id = f"{document[0]}-{chunk_number}"

            if not isinstance(chunk, dict) or not chunk:
                logger.error("Chunking failed - chunk %s is blank or malformed", raw_chunk_id)
                continue

            if not isinstance(chunk.get("metadata"), dict):
                logger.error(
                    "Chunking failed - chunk %s has blank or malformed metadata", raw_chunk_id
                )
                continue

            chunk_metadata = chunk.get("metadata")
            metadata_page = chunk_metadata.get("page_number")

            # Validate chunk page number
            if (
                not isinstance(metadata_page, int)
                or isinstance(metadata_page, bool)
                or int(metadata_page) <= 0
            ):
                logger.error(
                    "Chunking failed - chunk %s metadata has invalid page number", raw_chunk_id
                )
                continue

            chunk_text = chunk.get("text")

            if isinstance(chunk_text, str) and chunk_text.strip():
                document_chunks.append(
                    {
                        "chunk_id": raw_chunk_id,
                        "document_id": document[0],
                        "page_number": chunk_metadata.get("page_number"),
                        "title": document[4],
                        "url": f"{NTRS_URL}{document[2]}",
                        "text": chunk_text,
                    }
                )
            else:
                logger.error(
                    "Text chunking error - chunk %s has blank or unusable text.", raw_chunk_id
                )

        if document_chunks:
            extracted_count += 1
            total_chunk_count += len(document_chunks)
            combined_chunks.extend(document_chunks)

            logger.info("Text chunking - added chunks from document ID: %i", document[0])
        else:
            empty_doc_count += 1
            logger.error("Text chunking error - unable to add chunks from document %i", document[0])

    logger.info(
        "Text extraction - extracted text from %i documents, %i documents were blank, %i documents failed extraction",
        extracted_count,
        empty_doc_count,
        failed_count,
    )
    logger.info("Text chunking - extracted a total of %i chunks from documents", total_chunk_count)
    return combined_chunks


def build_index(chunks: list[Chunk]) -> bm25s.BM25:
    """Build the BM25 index from extracted chunks."""

    # Remove chunks with empty text
    raw_chunk_count = len(chunks)
    chunks = [chunk for chunk in chunks if chunk["text"].strip()]
    logger.info("Removed %i chunks before building index", raw_chunk_count - len(chunks))

    # Check that there exists at least one chunk before building
    if not chunks:
        raise ValueError("Cannot build index from empty corpus")

    logger.info("Building BM25 index from %i chunks", len(chunks))
    corpus = [chunk["text"] for chunk in chunks]
    tokenized_corpus = bm25s.tokenize(corpus, stopwords="english")
    retriever = bm25s.BM25(corpus=chunks)
    retriever.index(tokenized_corpus)
    retriever.save(INDEX_PATH, corpus=chunks)

    logger.info("BM25 index built")
    return retriever


def doc_search_lexical(retriever: bm25s.BM25, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Accept the BM25 index, chunks, query, and k. Return seach results"""
    logger.info("Searching combined text")
    tokenized_query = bm25s.tokenize(query, stopwords="english")

    results, scores = retriever.retrieve(tokenized_query, k=k)
    return results, scores


def main() -> None:
    logging.basicConfig(filename=DEBUG_LOG_FILENAME, encoding="utf-8", level=logging.DEBUG)
    logger.info("\n************************\n" * 4)

    # Build download database
    init_download_db()

    # Create download path if it doesn't exist
    DOWNLOAD_PATH.mkdir(parents=True, exist_ok=True)

    # Populate the database with a list of available PDFs, then download them
    with httpx.Client(timeout=120.0) as client:
        with closing(sqlite3.connect(DOWNLOAD_DB_PATH)) as conn:
            # Get a list of reports with available PDFS, save document IDs, URLs, etc.
            get_metadata(client, conn)

            # Loop through all PDFs once and attempt to download
            download_files(client, conn)

            # Create chunks by combining document metadata with extracted text
            combined_chunks = extract_pdfs(conn.cursor())

    # Build the index and save it, return the built index
    retriever = build_index(combined_chunks)

    # Run each test query through the retriever and print the top K results
    run_results = {"k": K, "queries": []}
    for query in TEST_QUERIES:
        logger.info("Running query: %s", query)
        print(f"Query: {query}\nResults:\n")

        query_results = []
        results, scores = doc_search_lexical(retriever, query, K)
        for i in range(results.shape[1]):
            result_chunk = results[0, i]
            query_results.append(
                {
                    "rank": i + 1,
                    "score": float(scores[0, i]),
                    "chunk_id": result_chunk["chunk_id"],
                    "document_id": result_chunk["document_id"],
                    "document_title": result_chunk["title"],
                    "page_number": result_chunk["page_number"],
                }
            )

            print(f"Document Title: {result_chunk['title']}, Page {result_chunk['page_number']}")
            print(f"Text:\n{result_chunk['text']}\n\n")
            logger.info(
                "Chunk Result: ID - %s, Score - %f, Document Title - %s, Page - %i",
                result_chunk["chunk_id"],
                scores[0, i],
                result_chunk["title"],
                result_chunk["page_number"],
            )

        run_results["queries"].append({"query": query, "results": query_results})

    # Print results to JSON file
    with open("run_results.json", mode="w", encoding="utf-8") as results_file:
        json.dump(run_results, results_file)

    logger.info("All PDFs examined")


if __name__ == "__main__":
    main()
