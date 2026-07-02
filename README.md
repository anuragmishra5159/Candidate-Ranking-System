# India Runs — Candidate Ranking System

A production-grade hybrid (rule-based + semantic) candidate ranking pipeline designed to evaluate candidates the way an expert technical recruiter would—looking beyond keywords to evaluate role fit, career trajectory, and behavioral signals.

This system parses a job description, scores candidates on multiple dimension weights, re-ranks the top shortlist semantically using local embeddings, and outputs a validated submission file. It is optimized to run fully offline without any external network dependency.

---

## Project Structure

The project has been refactored into a structured, production-grade Python package:

```
india_runs/
├── ranker/                    # Public API & Core Modules
│   ├── __init__.py            # Clean exports (run_pipeline, PipelineConfig)
│   ├── config.py              # Centralised configuration (Pydantic-ready)
│   ├── jd_parser.py           # Stage 1: JD parser (Gemini API with offline static fallback)
│   ├── scorer.py              # Stage 2: Pure multi-signal scorer (no-LLM)
│   ├── embed_filter.py        # Stage 3: SentenceTransformers semantic embedding filter
│   ├── pipeline.py            # Orchestrator (JSONL streaming for low memory footprint)
│   └── llm_client.py          # Gemini API Client wrapper with exponential backoff retries
│
├── tests/                     # 3-Tier Automated Test Suite
│   ├── conftest.py            # Shared test fixtures (candidate archetypes)
│   ├── unit/
│   │   ├── test_scorer.py     # White-box: testing of all mathematical score functions
│   │   ├── test_jd_parser.py  # White-box: testing parsing & fallbacks
│   │   └── test_embed_filter.py
│   ├── integration/
│   │   └── test_pipeline.py   # End-to-end integration test runs
│   └── blackbox/
│       └── test_submission.py # Submission format verification & constraint validation
│
├── scripts/
│   ├── run.sh                 # Unix launcher script
│   └── run.ps1                # Windows PowerShell launcher script
│
├── rank.py                    # Production CLI entry point
├── pyproject.toml             # Modern pyproject configuration (replaces requirements.txt)
├── Dockerfile                 # Container setup for reproducibility
├── submission_metadata.yaml   # Hackathon submission metadata
└── README.md                  # This documentation
```

---

## Core Algorithm & Weights

The scorer (`ranker/scorer.py`) evaluates each candidate on five sub-dimensions:

| Sub-Dimension | Default Weight | Description & Constraints |
|---|---|---|
| **Skill Match** | `40%` | Depth, proficiency (beginner to expert), and duration (capped at 24m) of must-have and nice-to-have skills. Features **fallback description mining** from the most recent 2 roles if the candidate's skills list is sparse. |
| **Experience Relevance** | `30%` | Total years of experience compared to the job description requirement, plus recency-weighted relevance of job titles and descriptions. |
| **Trajectory Signal** | `15%` | Career progression index, role seniority evolution, and stability. Applies a **job-hopping penalty** if average tenure is under 12 months. |
| **Platform Signal** | `10%` | Public GitHub activity scores, Redrob skill assessment outcomes, endorsements, and recruiter views. |
| **Availability Signal** | `5%` | Immediate availability flags, notice periods (penalized for 90+ days), and historical offer/interview acceptance rates. |

### Special Penalties & Filters
- **Non-Backend Role Penalty**: Candidates currently working as QA, Front-end, Graphic, Mobile, or Data Analyst roles receive a `20%` penalty to avoid incorrect high ranking due to keyword overlap.
- **Semantic Re-ranking**: The top `500` candidates by composite score are re-ranked using `all-MiniLM-L6-v2` embeddings, blended using a weight coefficient (default `0.85 * composite + 0.15 * semantic`) to break close ties with deep semantic context.

---

## Configuration

All configurations can be overridden using environment variables or overridden directly in the `PipelineConfig` class:

- `GEMINI_API_KEY`: Key to use Gemini LLM for Job Description parsing (falls back to static parse if not set or daily quota limit is reached).
- `RANKER_JD_PATH`: Custom path to JD text file (default: `./data/job_description.txt`).
- `RANKER_CANDIDATES_PATH`: Custom path to JSONL candidates (default: `./data/candidates.jsonl`).
- `RANKER_EMBED_TOP_K`: Number of candidates passed to semantic re-ranking (default: `500`).
- `RANKER_FINAL_TOP_K`: Shortlist size (default: `100`).

---

## Running the Pipeline

### Local Run
1. Install the package in editable mode:
   ```bash
   pip install -e .
   ```
2. Run the pipeline to generate `submission.csv`:
   ```bash
   python rank.py
   ```
3. To test with a smaller sample (e.g., first 1,000 candidates):
   ```bash
   python rank.py --sample 1000
   ```

### Running with Docker
Build and run the container to generate the submission:
```bash
docker build -t ranker .
docker run --rm -v ${PWD}/data:/app/data -v ${PWD}/output:/app/output ranker
```

---

## Testing

Run the automated test suite to verify unit logic, integration pipelines, and output correctness:
```bash
python -m pytest tests/
```
All tests run with local mock data and do not trigger any internet/API requests.
