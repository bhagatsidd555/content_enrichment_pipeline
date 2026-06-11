"""
LLM-Powered Content Enrichment Pipeline
Uses Ollama (local) for LLM inference - no API key required.
Model: llama3.2 (or any model pulled via `ollama pull <model>`)
"""

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Simulated databases
# ---------------------------------------------------------------------------
MEDIA_DB = [
    {
        "id": "img_001",
        "type": "image",
        "title": "Solar Farm Aerial View",
        "description": "Aerial photograph of a large utility-scale solar farm with thousands of photovoltaic panels arranged in rows across an open field.",
        "url": "https://images.example.com/solar-farm-aerial.jpg",
        "tags": ["solar", "renewable energy", "photovoltaic", "energy", "green", "aerial"],
    },
    {
        "id": "img_002",
        "type": "image",
        "title": "Offshore Wind Turbines at Sunset",
        "description": "Scenic photo of offshore wind turbines silhouetted against an orange sunset sky over the ocean.",
        "url": "https://images.example.com/offshore-wind-sunset.jpg",
        "tags": ["wind energy", "offshore", "turbines", "renewable", "ocean", "sunset"],
    },
    {
        "id": "img_003",
        "type": "image",
        "title": "Grid-Scale Battery Storage Facility",
        "description": "Interior view of a massive battery energy storage system (BESS) facility with rows of lithium-ion battery racks.",
        "url": "https://images.example.com/battery-storage-facility.jpg",
        "tags": ["battery", "storage", "lithium-ion", "grid", "energy storage", "BESS"],
    },
    {
        "id": "img_004",
        "type": "image",
        "title": "Rooftop Solar Panels on Suburban House",
        "description": "A modern suburban home with rooftop solar panels installed, showing integration of residential solar energy.",
        "url": "https://images.example.com/rooftop-solar-house.jpg",
        "tags": ["solar", "rooftop", "residential", "home", "panels", "household"],
    },
    {
        "id": "vid_001",
        "type": "video",
        "title": "How Solar Panels Work – Explained",
        "description": "Educational video explaining the photovoltaic effect and how solar panels convert sunlight into electricity, with 3D animations.",
        "url": "https://videos.example.com/how-solar-panels-work.mp4",
        "tags": ["solar", "education", "photovoltaic", "explainer", "science", "energy"],
    },
    {
        "id": "vid_002",
        "type": "video",
        "title": "Future of Wind Energy – Documentary Clip",
        "description": "A short documentary clip covering next-generation wind turbine designs and offshore wind farm construction.",
        "url": "https://videos.example.com/future-wind-energy.mp4",
        "tags": ["wind", "offshore", "documentary", "future", "turbines", "renewable"],
    },
]

LINKS_DB = [
    {
        "id": "link_001",
        "title": "IRENA – Global Renewable Energy Statistics",
        "description": "International Renewable Energy Agency's annual report on global renewable energy capacity and trends.",
        "url": "https://www.irena.org/publications/renewable-capacity-statistics",
        "tags": ["statistics", "global", "renewable", "data", "IRENA", "capacity"],
    },
    {
        "id": "link_002",
        "title": "NREL – Solar PV Cost Reduction Research",
        "description": "National Renewable Energy Laboratory research on solar photovoltaic cost reduction milestones and projections.",
        "url": "https://www.nrel.gov/solar/solar-cost-reduction.html",
        "tags": ["solar", "cost", "NREL", "research", "photovoltaic", "reduction"],
    },
    {
        "id": "link_003",
        "title": "IEA – Battery Storage Market Update",
        "description": "International Energy Agency update on the global battery energy storage market, deployment trends, and future outlook.",
        "url": "https://www.iea.org/reports/battery-storage",
        "tags": ["battery", "storage", "IEA", "market", "lithium", "grid", "deployment"],
    },
    {
        "id": "link_004",
        "title": "GWEC – Global Wind Energy Report",
        "description": "Global Wind Energy Council's comprehensive annual report on wind power installations, offshore growth, and policy landscape.",
        "url": "https://gwec.net/global-wind-report",
        "tags": ["wind", "offshore", "GWEC", "report", "global", "policy", "installations"],
    },
    {
        "id": "link_005",
        "title": "Carbon Brief – Climate Change and Energy Transition",
        "description": "In-depth analysis and journalism covering the intersection of climate science, policy, and the global energy transition.",
        "url": "https://www.carbonbrief.org/energy-transition",
        "tags": ["climate", "policy", "decarbonization", "transition", "science", "carbon"],
    },
    {
        "id": "link_006",
        "title": "Bloomberg NEF – Clean Energy Investment Tracker",
        "description": "Bloomberg New Energy Finance tracker showing global investment flows into clean energy sectors.",
        "url": "https://about.bnef.com/clean-energy-investment",
        "tags": ["investment", "finance", "clean energy", "Bloomberg", "NEF", "capital"],
    },
]

# ---------------------------------------------------------------------------
# Ollama helper
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"


def ollama_chat(prompt: str, model: str = DEFAULT_MODEL, temperature: float = 0.2) -> str:
    """
    Send a prompt to the local Ollama server and return the response text.
    Raises RuntimeError if Ollama is unreachable or returns an error.
    """
    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature},
    }
    log.info(f"Sending request to Ollama model='{model}'")
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        content = data["message"]["content"]
        log.info("Received response from Ollama (len=%d chars)", len(content))
        return content
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure it is running: `ollama serve`"
        )
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Ollama HTTP error: {e} – {resp.text}")
    except KeyError:
        raise RuntimeError(f"Unexpected Ollama response format: {resp.text}")


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------
def build_selection_prompt(article: str) -> str:
    media_json = json.dumps(MEDIA_DB, indent=2)
    links_json = json.dumps(LINKS_DB, indent=2)
    return f"""You are a senior content editor. Your task is to enrich an article by selecting the most relevant media and hyperlinks from the provided databases.

ARTICLE:
---
{article}
---

MEDIA DATABASE (images and videos):
{media_json}

LINKS DATABASE:
{links_json}

TASK:
Select exactly:
- 1 hero image (displayed prominently at the top of the article)
- 1 in-context image (displayed inline within the article body)
- 2 hyperlinks (embedded inline in the article text)

For each selection, briefly justify why it is the best match for the article content.

Respond ONLY with a valid JSON object (no markdown, no code fences, no extra text) in this exact format:
{{
  "hero_image": {{
    "id": "<media id>",
    "justification": "<why this image suits the article>"
  }},
  "inContext_image": {{
    "id": "<media id>",
    "justification": "<why this image suits the article>"
  }},
  "links": [
    {{
      "id": "<link id>",
      "justification": "<why this link is relevant>"
    }},
    {{
      "id": "<link id>",
      "justification": "<why this link is relevant>"
    }}
  ]
}}"""


def build_placement_prompt(article: str, selections: dict) -> str:
    return f"""You are a senior content editor. You have selected specific media and hyperlinks to enrich an article. Now determine the EXACT placement for each item.

ARTICLE:
---
{article}
---

SELECTED ITEMS:
- Hero Image ID: {selections['hero_image']['id']}
- In-Context Image ID: {selections['inContext_image']['id']}
- Link 1 ID: {selections['links'][0]['id']}
- Link 2 ID: {selections['links'][1]['id']}

TASK:
For the in-context image, identify the exact sentence AFTER which the image should appear. Copy the sentence verbatim.
For each link, identify a SHORT PHRASE (3-7 words) from the article that the hyperlink should be anchored to. The phrase must appear verbatim in the article.

Respond ONLY with a valid JSON object (no markdown, no code fences, no extra text):
{{
  "inContext_image_after_sentence": "<exact sentence from article>",
  "link1_anchor_phrase": "<exact phrase from article for link 1>",
  "link2_anchor_phrase": "<exact phrase from article for link 2>"
}}"""


def build_anchor_text_prompt(article: str, link1: dict, link2: dict) -> str:
    return f"""You are a skilled content writer. Generate compelling, SEO-friendly anchor text for two hyperlinks that will be embedded in an article.

ARTICLE CONTEXT (first 500 chars):
{article[:500]}

LINK 1:
- Title: {link1['title']}
- Description: {link1['description']}
- URL: {link1['url']}

LINK 2:
- Title: {link2['title']}
- Description: {link2['description']}
- URL: {link2['url']}

TASK:
Generate new, compelling anchor text for each link. The anchor text should:
1. Be concise (3-7 words)
2. Be relevant to both the article and the link destination
3. Naturally fit into the flow of the article
4. Entice the reader to click

Respond ONLY with a valid JSON object (no markdown, no code fences, no extra text):
{{
  "link1_anchor_text": "<compelling anchor text for link 1>",
  "link2_anchor_text": "<compelling anchor text for link 2>"
}}"""


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------
def extract_json(text: str) -> dict:
    """
    Robustly extract a JSON object from LLM output which may contain
    markdown fences or extra prose.
    """
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?", "", text).strip()
    # Find the first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM output:\n{text}")
    try:
        return json.loads(match.group())
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON from LLM output: {e}\nRaw:\n{text}")


# ---------------------------------------------------------------------------
# DB lookup helpers
# ---------------------------------------------------------------------------
def get_media(media_id: str) -> dict:
    for item in MEDIA_DB:
        if item["id"] == media_id:
            return item
    raise ValueError(f"Media ID '{media_id}' not found in database")


def get_link(link_id: str) -> dict:
    for item in LINKS_DB:
        if item["id"] == link_id:
            return item
    raise ValueError(f"Link ID '{link_id}' not found in database")


# ---------------------------------------------------------------------------
# Markdown assembly
# ---------------------------------------------------------------------------
def build_markdown(article: str, hero: dict, in_ctx: dict, placement: dict, anchors: dict, link1: dict, link2: dict) -> str:
    """
    Assemble the final enriched Markdown document.
    """
    lines = []

    # Hero image at the top
    lines.append(f"![{hero['title']}]({hero['url']})")
    lines.append(f"*{hero['title']}*")
    lines.append("")

    # Inline hyperlinks in article body
    enriched = article

    # Replace anchor phrases with hyperlinks
    phrase1 = placement.get("link1_anchor_phrase", "")
    phrase2 = placement.get("link2_anchor_phrase", "")
    anchor1 = anchors.get("link1_anchor_text", link1["title"])
    anchor2 = anchors.get("link2_anchor_text", link2["title"])

    if phrase1 and phrase1 in enriched:
        enriched = enriched.replace(phrase1, f"[{anchor1}]({link1['url']})", 1)
        log.info("Embedded link1 at phrase: '%s'", phrase1)
    else:
        # Fallback: append at end of article
        enriched += f"\n\n[{anchor1}]({link1['url']})"
        log.warning("link1 anchor phrase not found in article; appended at end")

    if phrase2 and phrase2 in enriched:
        enriched = enriched.replace(phrase2, f"[{anchor2}]({link2['url']})", 1)
        log.info("Embedded link2 at phrase: '%s'", phrase2)
    else:
        enriched += f"\n\n[{anchor2}]({link2['url']})"
        log.warning("link2 anchor phrase not found in article; appended at end")

    # Insert in-context image after target sentence
    target_sentence = placement.get("inContext_image_after_sentence", "")
    img_md = f"\n\n![{in_ctx['title']}]({in_ctx['url']})\n*{in_ctx['title']}*\n"

    if target_sentence and target_sentence in enriched:
        enriched = enriched.replace(target_sentence, target_sentence + img_md, 1)
        log.info("Inserted in-context image after sentence: '%s...'", target_sentence[:60])
    else:
        # Fallback: insert after first paragraph break
        enriched = enriched.replace("\n\n", "\n\n" + img_md, 1)
        log.warning("Target sentence not found; inserted in-context image after first paragraph")

    lines.append(enriched)
    lines.append("")
    lines.append("---")
    lines.append(f"*Enriched on {datetime.now().strftime('%Y-%m-%d %H:%M')} using LLM-Powered Content Enrichment Pipeline*")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(article_path: str, model: str = DEFAULT_MODEL, output_path: str | None = None):
    # --- Load article ---
    path = Path(article_path)
    if not path.exists():
        log.error("Article file not found: %s", article_path)
        sys.exit(1)
    article = path.read_text(encoding="utf-8")
    log.info("Loaded article: %s (%d chars)", article_path, len(article))

    # --- Step 1: Selection ---
    log.info("=== STEP 1: LLM Selection ===")
    selection_prompt = build_selection_prompt(article)
    selection_raw = ollama_chat(selection_prompt, model=model)
    log.debug("Selection raw response:\n%s", selection_raw)

    selections = extract_json(selection_raw)
    log.info("Selected hero_image: %s | inContext_image: %s | links: %s, %s",
             selections["hero_image"]["id"],
             selections["inContext_image"]["id"],
             selections["links"][0]["id"],
             selections["links"][1]["id"])
    log.info("Hero justification: %s", selections["hero_image"]["justification"])
    log.info("InContext justification: %s", selections["inContext_image"]["justification"])
    log.info("Link1 justification: %s", selections["links"][0]["justification"])
    log.info("Link2 justification: %s", selections["links"][1]["justification"])

    # Resolve DB objects
    hero = get_media(selections["hero_image"]["id"])
    in_ctx = get_media(selections["inContext_image"]["id"])
    link1 = get_link(selections["links"][0]["id"])
    link2 = get_link(selections["links"][1]["id"])

    # --- Step 2: Placement ---
    log.info("=== STEP 2: LLM Placement ===")
    placement_prompt = build_placement_prompt(article, selections)
    placement_raw = ollama_chat(placement_prompt, model=model)
    log.debug("Placement raw response:\n%s", placement_raw)
    placement = extract_json(placement_raw)
    log.info("Placement: in-context image after: '%s...'", placement.get("inContext_image_after_sentence", "")[:60])
    log.info("Link1 anchor phrase: '%s'", placement.get("link1_anchor_phrase", ""))
    log.info("Link2 anchor phrase: '%s'", placement.get("link2_anchor_phrase", ""))

    # --- Step 3: Anchor Text Generation ---
    log.info("=== STEP 3: LLM Anchor Text Generation ===")
    anchor_prompt = build_anchor_text_prompt(article, link1, link2)
    anchor_raw = ollama_chat(anchor_prompt, model=model)
    log.debug("Anchor text raw response:\n%s", anchor_raw)
    anchors = extract_json(anchor_raw)
    log.info("Anchor text 1: '%s'", anchors.get("link1_anchor_text", ""))
    log.info("Anchor text 2: '%s'", anchors.get("link2_anchor_text", ""))

    # --- Step 4: Build enriched Markdown ---
    log.info("=== STEP 4: Assembling Enriched Markdown ===")
    enriched_md = build_markdown(article, hero, in_ctx, placement, anchors, link1, link2)

    # --- Write output ---
    if output_path is None:
        stem = path.stem
        output_path = str(path.parent / f"{stem}_enriched.md")

    Path(output_path).write_text(enriched_md, encoding="utf-8")
    log.info("✅ Enriched article saved to: %s", output_path)
    print(f"\n✅ Done! Enriched article saved to: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM-Powered Content Enrichment Pipeline (uses Ollama locally)"
    )
    parser.add_argument(
        "article",
        help="Path to the input article (.md or .txt)"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name to use (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path for the enriched output .md file (default: <input>_enriched.md)"
    )
    args = parser.parse_args()
    run_pipeline(args.article, model=args.model, output_path=args.output)



  
print("project is running ")