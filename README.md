# RAG-based search of NASA's Technical Reports using NTRS

Experimental retrieval augmented generation system built on NASA's NTRS collection. The application queries the NTRS API for relevant documents, tracks document downloads, and uses PyMuPDF4LLM for text extraction. 

# Usage
**Warning**: argparse is not yet implemented, so the script runs as a monolith currently.  
After cloning and setting up your virtual environment, you can run with either  
`py src/nasa_ntrs_rag/app.py ` or `nasa-ntrs-rag`  
The script will pull the metadata from the NTRS API, parse the response into individual document metadata, and begin downloading the PDFs from the appropriate URL. Once an attempt has been made to download the PDFs, the text from the downloaded files will be extracted, chunked, and indexed. The set of test questions will be queried seuqentially, and the output will show the k best answers after each question.

**Terminal Output**  
```  
Query: What class receivers are DORIS satellites equipped with  
Results:

Document Title: DPOD2020: A DORIS Extension of the ITRF2020 for Precise Orbit Determination, Page 18  
Text:
- 597 in the ITRF2020 complement. Second we observe that the DPOD2020 vs. 

- 598 DPOD2014 differences are larger prior to the launch of Jason-2 in July 

- 599 2008 (of order 1-2.5 mm). These larger differences result from the higher 

- 600 positional uncertainties for the DORIS stations since the DORIS on-orbit 

- 601 receivers could only track 1-2 DORIS stations at one time before July 2008. 

- 602 After July 2008, all the new DORIS satellites were equipped with DGXX- 

- 603 class receivers that could track up to seven DORIS beacons, hence this  
...  
```

**File Output: run_results.json**
```json
{  
    "query": "What class receivers are DORIS satellites equipped with",
    "results": [
        {
            "chunk_id": "20230014981-17",
            "document_id": 20230014981,
            "document_title": "DPOD2020: A DORIS Extension of the ITRF2020 for Precise Orbit Determination",
            "page_number": 18,
            "rank": 1,
            "score": 7.16797637939453
        },
        {
            "chunk_id": "20240014692-0",
            "document_id": 20240014692,
            "document_title": "Generating Dominating Sets Using Locally Defined Centrality Measures",
            "page_number": 1,
            "rank": 2,
            "score": 3.48794603347778
        },
        {
            "chunk_id": "20230014981-21",
            "document_id": 20230014981,
            "document_title": "DPOD2020: A DORIS Extension of the ITRF2020 for Precise Orbit Determination",
            "page_number": 22,
            "rank": 3,
            "score": 3.15788221359253
        }
    ]
},
```
**To-do**: Add argparse functionality to separate the document download, extracting/chunking/indexing, and query steps. This will also allow interactive querying.

# Pipeline

## Ingestion Flow

### Data Sources
The application queries the NTRS pubsearch server for a list of downloadable articles matching a subject code, which is parsed and saved to a SQLite database. Then the application iterates through all undownloaded articles, downloads the file, and updates the article status. Currently only reports with subject code of 'Space Communications, Spacecraft Communications, Command and Tracking' are downloaded.

### Parsing/Chunking

The application iterates through each downloaded PDF, and uses PyMuPDF4LLM to extract the text into fixed size chunks, where each chunk represents a page. Currently there is no overlapping chunking, implementation is planned for later.

### Embedding

## Query Flow

### Lexical Search

The application uses BM25 (specifically the bm25s library) for keyword search, and returns the top K best matches.

### User Query Embedding and Search

### Prompt Engineering

### Semantic Search

# Benchmarks
Recall@K results for a limited dataset of 11 PDFs with the subject code 'Space Communications, Spacecraft Communications, Command and Tracking'. 

## Document-level Recall@K with BM25

| Query | Relevant Document IDs | Recall@1 | Recall@3 | Recall@5 |
| :---- | :-------------------- | :------: | :------: | :------: |
| Is the Morse-Lyapunov controller fuel optimal | 20250003112| 1.0 | 1.0 | 1.0 |
| What are the parameters of TIRS-2 | 20210012997 | 1.0 | 1.0 | 1.0 |
| What class receivers are DORIS satellites equipped with | 20230014981 | 1.0 | 1.0 | 1.0 |
| What is a Luby transform | 20230007643 | 1.0 | 1.0 | 1.0 |
| What is the best performing centrality measure of node clusters | 20240014692 | 1.0 | 1.0 | 1.0 |
| Where is the DSS-25 station located | 20230010185 |  1.0 | 1.0 | 1.0 |
| What is the role of polyvinyl alcohol in Bi electroplating | 20260002377 | 1.0 | 1.0 | 1.0 |

## Chunk-level Recall@K with BM25

| Query | Relevant Chunk IDs | Recall@1 | Recall@3 | Recall@5 |
| :---- | :-------------------- | :------: | :------: | :------: |
| Is the Morse-Lyapunov controller fuel optimal | 20250003112-9| 0.0 | 1.0 | 1.0 |
| What are the parameters of TIRS-2 | 20210012997-0 | 0.0 | 1.0 | 1.0 |
| What class receivers are DORIS satellites equipped with | 20230014981-17 | 1.0 | 1.0 | 1.0 |
| What is a Luby transform | 20230007643-3, 20230007643-4 | 0.5 | 0.5 | 1.0 |
| What is the best performing centrality measure of node clusters | 20240014692-1 | 1.0 | 1.0 | 1.0 |
| Where is the DSS-25 station located | 20230010185-5, 20230010185-10 |  0.5 | 0.5 | 0.5 |
| What is the role of polyvinyl alcohol in Bi electroplating | 20260002377-1, 20260002377-2, 20260002377-4 | 0.33 | 1.0 | 1.0 |

# Current Status

| Feature                             | Status    |
| :---------------------------------- | :-------: |
| NTRS API integration                | Completed |
| Publication filtering               | Completed |
| Increase number of subjects         | Pending   |
| Tracked downloads, basic            | Completed |
| Multi-threaded downloads            | Pending   |
| PDF text extraction                 | Completed |
| Text chunking, basic                | Completed |
| Top K keyword retrieval, basic      | Completed |
| Recall@K benchmark for BM25 results | Completed |
| Text embedding                      | Pending   |
| Embedding-based retrieval, basic    | Pending   |
| User query embedding                | Pending   |
| Vector querying                     | Pending   |
| Prompt construction                 | Pending   |
| LLM response generation             | Pending   |
| Split into Indexing API/Query API   | Pending   |
| pytest - Basic retrieval            | Completed |