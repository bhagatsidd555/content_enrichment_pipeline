# LLM-Powered Content Enrichment Pipeline

## Executive Summary

This tool automates enrichment of draft articles by using a **locally-running LLM via Ollama** — no API key, no cloud, no cost. Given an article, the pipeline:

1. **Selects** the best hero image, in-context image, and two hyperlinks from simulated databases using the LLM.
2. **Places** each item at the most contextually appropriate location in the article.
3. **Generates** compelling anchor text for each hyperlink.
4. **Outputs** a single enriched Markdown file.

**Design philosophy:** Keep the system simple, transparent, and fully local. Each LLM call has a single, focused responsibility (selection → placement → anchor text). All LLM decisions are logged with justifications, making the pipeline auditable and debuggable.

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- A model pulled in Ollama (e.g. `llama3.2`)

---

## Installation & Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama

Download from [https://ollama.com](https://ollama.com), then:

```bash
# Pull a model (one-time setup)
ollama pull llama3.2

# Start the Ollama server (keep this running in a terminal)
ollama serve
```

> **Tip:** On most systems, after installing Ollama, it starts automatically. You can check by visiting `http://localhost:11434` in your browser.

---

## Usage

```bash
# Basic usage
python run.py sample_article.md

# Specify a different Ollama model
python run.py sample_article.md --model mistral

# Specify a custom output path
python run.py sample_article.md --output my_enriched_article.md

# Full example
python run.py sample_article.md --model llama3.2 --output enriched/output.md
```

### Output

- **Enriched Markdown file** (default: `<input_name>_enriched.md`)
- **pipeline.log** — full log of all LLM decisions and placements (created in working directory)

---

## Project Structure

```
content_enrichment_pipeline/
├── run.py                  # Main pipeline script
├── sample_article.md       # Example article (renewable energy)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Prompt Engineering Strategy

The pipeline uses **three focused prompts**, each with a single responsibility (separation of concerns):

### Prompt 1 – Selection (`build_selection_prompt`)

**Technique: Structured output + Chain-of-Thought with justification**

The prompt includes the full article text, the complete media database (as JSON), and the complete links database (as JSON). It asks the LLM to:
- Select exactly 1 hero image, 1 in-context image, and 2 links
- Justify each choice

**Why justification?** Requiring justification forces the model to reason about relevance rather than picking randomly — this is a chain-of-thought technique. It also makes the output auditable in the logs.

**Why full DB as JSON?** The simulated DB is small enough to fit in context. In production, you would use vector similarity search to pre-filter candidates and pass only the top N.

**Output format:** Strict JSON — no prose, no fences — to make parsing reliable.

---

### Prompt 2 – Placement (`build_placement_prompt`)

**Technique: Reference-by-example (few-shot lite), exact verbatim extraction**

The prompt passes the article and the IDs of the selected items, then asks the model to:
- Return the **exact sentence** after which the in-context image should appear
- Return **exact 3–7 word phrases** from the article to anchor the hyperlinks

**Why exact phrases?** We use simple Python `str.replace()` for insertion. Asking the model for verbatim text from the article avoids brittle regex and ensures placement precision. If the phrase isn't found (due to hallucination), the code falls back gracefully.

**Temperature: 0.2** — low temperature here because we want the model to copy text accurately, not be creative.

---

### Prompt 3 – Anchor Text (`build_anchor_text_prompt`)

**Technique: Persona + criteria-based generation**

The prompt gives the model a "skilled content writer" persona and provides explicit criteria (concise, relevant, enticing, 3–7 words). It passes the link metadata (title, description, URL) and article context.

**Why not reuse the original link titles?** The assignment specifically requires generated anchor text that naturally fits the article and is compelling to readers — generic titles like "NREL – Solar PV Cost Reduction Research" don't read naturally in inline prose.

---

## Technical Design & Architecture

```
Input Article (.md or .txt)
        │
        ▼
┌──────────────────┐
│  Step 1: SELECT  │  ← LLM call: picks hero img, ctx img, 2 links
│  (Ollama/LLM)    │    with justifications
└────────┬─────────┘
         │ selections (JSON)
         ▼
┌──────────────────┐
│  Step 2: PLACE   │  ← LLM call: finds exact sentence & phrases
│  (Ollama/LLM)    │    for insertion points
└────────┬─────────┘
         │ placement (JSON)
         ▼
┌──────────────────┐
│  Step 3: ANCHOR  │  ← LLM call: generates anchor text for links
│  (Ollama/LLM)    │
└────────┬─────────┘
         │ anchor texts (JSON)
         ▼
┌──────────────────┐
│  Step 4: ASSEMBLE│  ← Pure Python: str.replace() insertions
│  (build_markdown)│    + Markdown formatting
└────────┬─────────┘
         │
         ▼
   Enriched .md File
```

**Why three separate LLM calls instead of one mega-prompt?**

A single prompt asking for selection + placement + anchor text + final markdown would be very long, complex, and prone to errors. Breaking it into focused steps:
- Makes each prompt simpler and easier to reason about
- Allows independent error handling per step
- Makes the pipeline easier to test and debug
- Mirrors real-world multi-step agentic pipelines

**Why Ollama instead of a cloud API?**

The assignment explicitly allows local open-source models. Ollama runs models like `llama3.2` and `mistral` locally with zero API cost, no rate limits, and no data leaving the machine. This is production-appropriate for on-premise deployments.

---

## Error Handling

| Scenario | Handling |
|---|---|
| Ollama not running | `RuntimeError` with clear message: "run `ollama serve`" |
| LLM returns malformed JSON | `extract_json()` strips markdown fences, uses regex fallback |
| LLM hallucinates a media/link ID | `get_media()` / `get_link()` raise `ValueError` with the bad ID |
| Anchor phrase not found in article | Falls back to appending link at end of article, logs a WARNING |
| In-context image sentence not found | Falls back to inserting after first paragraph break |
| Input file not found | Logs error + `sys.exit(1)` |

All LLM decisions (selections + justifications, placement targets, anchor text) are logged to both stdout and `pipeline.log`.

---

## Assumptions & Trade-offs

| Assumption / Trade-off | Reason |
|---|---|
| In-memory simulated databases | Assignment requirement. Production would use a database (PostgreSQL, Elasticsearch, etc.) with vector similarity search |
| Three sequential LLM calls | Simplicity and debuggability over raw speed. Could be parallelized where independent |
| `str.replace()` for insertion | Avoids complex AST/Markdown parsing. Sufficient for the assignment scope; production would use a proper Markdown parser (e.g., `mistletoe`) |
| Low temperature (0.2) | Favors precision and reproducibility over creativity for structured tasks |
| `llama3.2` as default model | Good balance of speed and quality on consumer hardware. Swap for `mistral` or `llama3.1:8b` as needed |
| No retry logic on LLM failures | Would add for production; kept simple for 24h scope |
| Single output file | Assignment requirement; production might update a CMS directly via API |

---

## Example Output

After running `python run.py sample_article.md`, you get `sample_article_enriched.md` with:

- A hero image at the top
- An inline image after a relevant paragraph
- Two hyperlinks embedded in the article body with generated anchor text
- A timestamp footer

---

## Tested Models

| Model | Pull command | Notes |
|---|---|---|
| `llama3.2` | `ollama pull llama3.2` | Default, fast, good JSON output |
| `mistral` | `ollama pull mistral` | Good alternative, slightly larger |
| `llama3.1:8b` | `ollama pull llama3.1:8b` | More capable, requires ~5GB RAM |
| `phi3` | `ollama pull phi3` | Very fast, smaller context window |
# content_enrichment_pipeline
