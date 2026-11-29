# Advanced RAG System

## 1. Introduction

This project implements an Advanced Retrieval-Augmented Generation (RAG) system using Python and Google's Gemini API.

Unlike a basic RAG implementation, this system uses multiple retrieval and optimization techniques to improve the relevance of retrieved information and the quality of generated answers.

The system accepts TXT and PDF documents and allows users to continuously ask questions about their documents through a command-line interface.

The implementation uses procedural programming. It does not use classes, LangChain, or an external vector database.

## 2. Features

- Supports TXT and PDF documents.
- Extracts and cleans document text.
- Preserves PDF page numbers.
- Implements parent-child chunking.
- Generates embeddings using Gemini.
- Uses NumPy for vector similarity calculations.
- Implements BM25 keyword retrieval.
- Supports query rewriting.
- Implements multi-query retrieval.
- Combines retrieval results using Reciprocal Rank Fusion (RRF).
- Uses Gemini for LLM-based reranking.
- Implements contextual compression.
- Generates answers using Gemini.
- Provides source references in generated answers.
- Supports continuous question-answering through the CLI.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Gemini API | Query rewriting, reranking, compression, answer generation |
| Gemini Embeddings | Document and query embeddings |
| NumPy | Vector operations and cosine similarity |
| BM25 | Keyword retrieval |
| Reciprocal Rank Fusion | Combining retrieval rankings |
| PyPDF | PDF text extraction |
| python-dotenv | Environment variable management |

## 4. Download the Project from GitHub

First, install Git if it is not already installed.

Git download:

https://git-scm.com/downloads

Open PowerShell or a terminal.

Navigate to the directory where you want to place the project.

For example, on Windows:

```powershell
cd D:\Projects
```

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/advanced-rag.git
```

Replace YOUR_USERNAME with the GitHub username that owns the repository.

Alternatively, you can download the project manually:

1. Open the project's GitHub repository.
2. Click the green Code button.
3. Select Download ZIP.
4. Extract the downloaded ZIP file into your desired directory.

## 5. Folder Structure

The project should have the following structure:

```text
advanced-rag/
│
├── advanced_rag.py
├── helper.py
├── .env
├── requirements.txt
└── README.md
```

File descriptions:

- advanced_rag.py: Main program and complete Advanced RAG pipeline.
- helper.py: Document loading, text cleaning, chunking, and tokenization.
- .env: Gemini API key and model configuration.
- requirements.txt: Required Python packages.
- README.md: Installation and usage instructions.

## 6. Get Gemini API and Configure .env

This project uses Google's Gemini API.

Follow these steps:

1. Open Google AI Studio:

   https://aistudio.google.com/

2. Sign in using your Google account.

3. Navigate to the API key section.

4. Create a new API key.

5. Copy the generated API key.

Now open the `.env` file in your project directory.

Add your API key:

```env
GEMINI_API_KEY=your_actual_api_key
```

Your complete `.env` file should look like this:

```env
GEMINI_API_KEY=your_actual_api_key

GEMINI_MODEL=gemini-3.8-flash

GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

You can change the model names if necessary, provided the selected models are supported by your Gemini API account.

Important:

- Never share your API key.
- Never upload your actual .env file to a public GitHub repository.
- Gemini API usage may be subject to pricing and rate limits.

Gemini API documentation:

https://ai.google.dev/gemini-api/docs

## 7. Create a Virtual Environment

Open PowerShell or a terminal inside the project directory.

### Windows

Create a virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Linux / macOS

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

## 8. Install Dependencies

Make sure your virtual environment is activated.

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Wait until the installation finishes.

## 9. Run the Program

Execute:

```bash
python advanced_rag.py
```

The program will ask you to enter the path of your document.

Supported formats:

- .txt
- .pdf

You can provide an absolute or relative file path.

For example:

```text
D:\Documents\Research.pdf
```

After document processing, you can start asking questions.

Type `exit` or `quit` to close the program.

## 10. Sample Program Execution

The following is an illustrative execution.

```text
============================================================
                 ADVANCED RAG SYSTEM
============================================================

Enter the path of your TXT/PDF file:
D:\Documents\Research.pdf

Loading document...
Document loaded successfully.

Creating parent chunks...
Parent chunks: 35

Creating child chunks...
Child chunks: 112

Generating embeddings...
Vector database created successfully.

Creating BM25 index...
BM25 index created successfully.

============================================================
DOCUMENT READY!
You can now ask questions about your document.
Type 'exit' or 'quit' to close the program.
============================================================

Your question: What is machine learning?

Rewriting query...
Generated search queries: 4

Performing multi-query hybrid retrieval...

Retrieving results for query 1...
Retrieving results for query 2...
Retrieving results for query 3...
Retrieving results for query 4...

Combining retrieval results using RRF...

Reranking retrieved chunks...

Compressing context...

Building final prompt...

Generating answer using Gemini...

============================================================
ANSWER:
============================================================

Machine learning is a branch of artificial intelligence
that enables computer systems to learn patterns from
data and use those patterns to make predictions or
decisions.

It involves training algorithms using datasets rather
than explicitly programming every possible outcome.

[S1] [S2]

SOURCES:
[S1] PDF Page: 4
[S2] PDF Page: 7

============================================================

Your question: What are the applications of machine learning?

Rewriting query...
Generated search queries: 4

Performing multi-query hybrid retrieval...

Retrieving results for query 1...
Retrieving results for query 2...
Retrieving results for query 3...
Retrieving results for query 4...

Combining retrieval results using RRF...

Reranking retrieved chunks...

Compressing context...

Building final prompt...

Generating answer using Gemini...

============================================================
ANSWER:
============================================================

Machine learning has several applications, including
image recognition, natural language processing,
recommendation systems, and predictive analytics.

[S1] [S3]

SOURCES:
[S1] PDF Page: 8
[S2] PDF Page: 11
[S3] PDF Page: 14

============================================================

Your question: exit

Exiting Advanced RAG...
```

Actual output, retrieved chunks, and page numbers depend on the document.

## 11. How the Advanced RAG System Works

### Step 1: Document Loading

The program accepts a PDF or TXT file.

For PDFs, PyPDF extracts the text page by page. Page numbers are preserved for source references.

### Step 2: Text Cleaning

Unnecessary whitespace and line breaks are removed to make the extracted text easier to process.

### Step 3: Parent-Child Chunking

Instead of dividing the entire document into equally sized chunks, this implementation uses two levels of chunking.

Parent chunks:
- 600 words.
- 80 words overlap.

Child chunks:
- 180 words.
- 40 words overlap.

Child chunks are used for retrieval, while their corresponding parent chunks provide additional context during answer generation.

This helps retrieve precise information without losing its surrounding context.

### Step 4: Embedding Generation

Gemini converts every child chunk into a numerical vector.

These vectors represent the semantic meaning of the chunks.

The embeddings are normalized and stored in a NumPy array.

### Step 5: Keyword Indexing

BM25 creates an index of the document chunks.

It allows the system to retrieve information based on keyword relevance.

### Step 6: Query Rewriting

When a user asks a question, Gemini generates three alternative search queries.

The original question is also retained.

For example:

Original question:

"What are the benefits of neural networks?"

Alternative queries:

- Advantages of artificial neural networks.
- Applications and benefits of neural network models.
- How neural networks improve machine learning systems.

This allows the retrieval system to search for information using different expressions of the same question.

### Step 7: Multi-Query Hybrid Retrieval

Each search query is processed using two retrieval methods.

Vector retrieval:
- Converts the query into an embedding.
- Calculates cosine similarity against document embeddings.
- Retrieves the most semantically relevant chunks.

Keyword retrieval:
- Tokenizes the query.
- Uses BM25 to identify relevant chunks.
- Retrieves chunks with matching keywords.

This process is repeated for all four queries.

### Step 8: Reciprocal Rank Fusion

The results from all retrieval operations are combined using RRF.

Formula:

RRF(d) = Σ 1 / (k + rank(d))

Where:

- d = document chunk.
- k = ranking constant (60).
- rank(d) = position of the chunk in a retrieval result.

Chunks that appear near the top of multiple retrieval rankings receive higher combined scores.

### Step 9: LLM-Based Reranking

The top 12 candidate chunks are passed to Gemini.

Gemini evaluates their relevance to the original question and selects the five most relevant chunks.

This provides an additional relevance-filtering stage after the initial retrieval.

### Step 10: Contextual Compression

The selected chunks are passed to Gemini again.

Gemini extracts the information relevant to the question and removes unnecessary content.

Source labels are preserved so that the final answer can reference the retrieved material.

### Step 11: Prompt Construction

The compressed context is combined with the original question.

The prompt instructs Gemini to:

- Answer using the document context.
- Avoid inventing information.
- State when information is unavailable.
- Include supporting source labels.

### Step 12: Answer Generation

The final prompt is sent to Gemini.

Gemini generates the answer, which is displayed in the terminal along with the corresponding PDF page references.

## 12. Important Notes

### API Usage

This implementation makes multiple Gemini API calls.

For each question, it generally performs:

- 1 query rewriting call.
- 4 query embedding operations.
- 1 reranking call.
- 1 contextual compression call.
- 1 final answer-generation call.

Document embeddings are generated during startup in batches.

Consequently, this implementation uses more API resources than basic or Hybrid RAG.

Check current pricing and usage limits:

https://ai.google.dev/gemini-api/docs/pricing

### In-Memory Storage

The vector embeddings and BM25 index are stored in RAM.

When the program restarts, the document must be processed again and its embeddings regenerated.

### PDF Limitations

PyPDF extracts text from PDFs but does not perform OCR.

Scanned PDFs containing only images may not produce extractable text.

### Conversation History

The current implementation treats every question independently.

It does not retain previous questions or answers as conversational context.

### GitHub Security

Create a `.gitignore` file containing:

```gitignore
.env
venv/
__pycache__/
*.pyc
```

Never upload your actual Gemini API key to GitHub.
