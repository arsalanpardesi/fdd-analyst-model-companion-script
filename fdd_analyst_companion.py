#!/usr/bin/env python3
"""
FDD Analyst Companion Script
----------------------------
A standalone tool to process financial PDFs (10-K, 10-Q, or transcripts),
chunk them into diligence-relevant items, run inference via various backends 
(Ollama, llama-cpp-python, or Unsloth), and generate structured Buy-Side 
diligence reports.

Requirements:
    pip install pypdf

Depending on your backend:
    Ollama:      No extra python library needed (requires local Ollama server running)
    llama.cpp:   pip install llama-cpp-python
    Unsloth:     pip install unsloth (requires GPU) (recommended)

Usage:
    # 1. Run using Ollama served model:
    python fdd_analyst_companion.py --pdf acme_10k.pdf --backend ollama --ollama-model apardesi/fdd-analyst-gemma4

    # 2. Run locally using GGUF file directly:
    python fdd_analyst_companion.py --pdf acme_10k.pdf --backend llamacpp --model-path ./gemma-4-e4b-it-fdd-analyst-grpo-bf16.gguf

    # 3. Run using Unsloth (Adapter or PyTorch Merged):
    python fdd_analyst_companion.py --pdf acme_10k.pdf --backend unsloth --model-path apardesi/gemma-4-e4b-it-fdd-analyst-grpo
"""

import argparse
import json
import os
import re
import urllib.request
import urllib.error

# Predefined keywords to filter out boilerplate and TOC sections
DILIGENCE_KEYWORDS = [
    "restructuring", "severance", "impairment", "write-down", "write-off", "writeoff",
    "one-time", "one time", "non-recurring", "nonrecurring", "unusual",
    "contingency", "contingent", "litigation", "lawsuit", "legal proceeding", "settlement",
    "covenant", "indebtedness", "credit facility", "revolver", "revolving", "term loan",
    "notes payable", "senior notes", "borrowing", "refinanc", "maturity",
    "lease", "finance lease", "operating lease", "pension", "postretirement", "opeb",
    "deferred revenue", "unearned revenue", "backlog", "remaining performance obligation",
    "allowance", "reserve", "accrual", "accrued", "provision",
    "related party", "related-party", "going concern", "material weakness",
    "internal control", "deferred consideration", "earn-out", "earnout", "contingent consideration",
    "guarantee", "off-balance", "factoring", "concentration", "discontinued operations",
    "goodwill", "intangible", "valuation allowance", "unrecognized tax", "warranty",
    "subsequent event", "commitment", "purchase obligation", "derivative", "hedge",
]

DEFAULT_SYSTEM_PROMPT = """You are a financial due-diligence (FDD) analyst. For each item you are given, reason along two axes and then advise the buyer.
1. Statement impact: which financial statements are affected -- P&L (pnl), balance sheet (bs), or neither when the information is insufficient (none) -- with a one-sentence justification per statement touched.
2. Categorization: which diligence categories apply -- Quality of Earnings (qoe), Net Working Capital (nwc), indebtedness, risk, or none -- each with an 'include because' sentence, plus one or two salient 'Not X because' exclusions.
Make the LAST line of your reasoning exactly:
LABELS: statement=<comma-separated>; categories=<comma-separated>
using only lowercase tokens from {pnl,bs,none} and {qoe,nwc,indebtedness,risk,none}, no spaces inside the lists.
Then give the answer: deal implications first, then buyer handling, using concrete mechanisms (EBITDA add-back, net-debt bridge, working-capital peg, escrow, SPA definitions). If the information is insufficient, say so and recommend specific follow-up questions for target management."""

DEFAULT_QUESTION = "What are the due diligence implications of this disclosure?"


def chunk_text(text, max_words=300, min_words=20):
    """Splits text into chunks of up to max_words, keeping sentences intact."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur, n = [], [], 0
    for s in sentences:
        w = len(s.split())
        if n + w > max_words and cur:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if len(c.split()) >= min_words]


def is_relevant(text):
    """Checks if a chunk contains FDD diligence keywords."""
    low = text.lower()
    return any(k in low for k in DILIGENCE_KEYWORDS)


def parse_pages(spec, total):
    """Parses 1-based page specs like '3-20' or '5,7' into 0-based page indices."""
    if not spec:
        return list(range(total))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a) - 1, int(b)))
        elif part:
            out.add(int(part) - 1)
    return sorted(p for p in out if 0 <= p < total)


def pdf_to_items(pdf_path, question=DEFAULT_QUESTION, max_words=300, do_filter=True, max_items=0, pages=None):
    """Extracts pages from a PDF and chunks them into model inputs."""
    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    base = os.path.basename(pdf_path)
    stem = re.sub(r"\W+", "_", os.path.splitext(base)[0]).strip("_") or "doc"
    items = []
    
    pages_to_process = parse_pages(pages, len(reader.pages))
    print(f"Extracting and chunking {len(pages_to_process)} pages from {base}...")
    
    for p in pages_to_process:
        page_text = reader.pages[p].extract_text() or ""
        for j, chunk in enumerate(chunk_text(page_text, max_words)):
            if do_filter and not is_relevant(chunk):
                continue
            items.append({
                "id": f"{stem}_p{p + 1}_{j}",
                "source": f"{base}, page {p + 1}",
                "context": chunk,
                "question": question,
            })
            
    if max_items and len(items) > max_items:
        items = items[:max_items]
        
    print(f"Found {len(items)} diligence-relevant passages.")
    return items


def parse_labels(gen):
    """Parses statement and category labels out of the generated response."""
    pred = {"statement": [], "categories": []}
    lines = gen.split("\n")
    for line in lines:
        if line.strip().upper().startswith("LABELS:"):
            # Format: LABELS: statement=pnl,bs; categories=qoe,risk
            m = re.search(r"statement=([^;]+)", line, re.I)
            if m:
                pred["statement"] = [x.strip().lower() for x in m.group(1).split(",")]
            m = re.search(r"categories=([^;]+)", line, re.I)
            if m:
                pred["categories"] = [x.strip().lower() for x in m.group(1).split(",")]
    return pred


def split_output(gen):
    """Splits the model's raw output into reasoning, labels, and answer."""
    # Strip any occurrences of native thinking control tokens if they leaked as text
    gen_clean = re.sub(r"<\|?channel\|?>(thought)?", "", gen, flags=re.I).strip()
    
    pred = parse_labels(gen_clean)
    idx = gen_clean.upper().rfind("LABELS:")
    if idx == -1:
        return gen_clean, pred, ""
    nl = gen_clean.find("\n", idx)
    reasoning = gen_clean[:idx].strip()
    answer = gen_clean[nl + 1:].strip() if nl != -1 else ""
    return reasoning, pred, answer


def format_messages(system_prompt, item):
    """Formats the system and user roles into standard chat message dictionaries."""
    user_prompt = f"Source: {item['source']}\n\nContext:\n{item['context']}\n\nQuestion:\n{item['question']}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]


def run_ollama(items, model, url, max_tokens, system_prompt):
    """Queries served Ollama model for each item."""
    print(f"Connecting to Ollama server at {url}...")
    gens = []
    
    for i, item in enumerate(items):
        msgs = format_messages(system_prompt, item)
        payload = json.dumps({
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens},
        }).encode("utf-8")
        
        req = urllib.request.Request(
            f"{url.rstrip('/')}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                msg = result["message"]
                # Ollama separates thought channel text into 'thinking' and final answer into 'content'
                if "thinking" in msg and msg["thinking"]:
                    full_content = f"thought\n{msg['thinking']}\n{msg['content']}"
                else:
                    full_content = msg["content"]
                gens.append(full_content)
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to connect to Ollama: {e}. Is Ollama running?")
            
        print(f"  Processed {i + 1}/{len(items)} items", flush=True)
    return gens


def run_llamacpp(items, model_path, clip_path, max_tokens, system_prompt):
    """Loads GGUF natively in python and runs inference."""
    try:
        from llama_cpp import Llama
    except ImportError:
        raise ImportError("llama-cpp-python is required to run the llamacpp backend. Install it using: pip install llama-cpp-python")

    print(f"Loading GGUF model: {model_path}...")
    chat_handler = None
    if clip_path:
        print(f"Loading GGUF Vision Projector: {clip_path}...")
        try:
            from llama_cpp.llama_chat_format import NanoLavaChatHandler
            chat_handler = NanoLavaChatHandler(clip_model_path=clip_path)
        except Exception as e:
            print(f"Warning: Failed to load vision projector ({e}). Running in text-only mode.")

    llm = Llama(
        model_path=model_path,
        chat_handler=chat_handler,
        n_ctx=4096,
        n_gpu_layers=-1,  # Offload all layers to GPU by default
        verbose=False
    )
    
    gens = []
    for i, item in enumerate(items):
        user_prompt = f"Source: {item['source']}\n\nContext:\n{item['context']}\n\nQuestion:\n{item['question']}"
        # Format the exact Gemma 4 prompt opening the native thought channel
        prompt = f"<|turn>system\n{system_prompt}<turn|>\n<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n<|channel>thought"
        
        response = llm(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            stop=["<turn|>"]
        )
        gen_text = response["choices"][0]["text"]
        # Prepend the channel token so it matches expected Unsloth output format
        gens.append(f"<|channel>thought{gen_text}")
        print(f"  Processed {i + 1}/{len(items)} items", flush=True)
    return gens


def run_unsloth(items, model_path, max_tokens, system_prompt):
    """Loads model using Unsloth and processes items in batches."""
    try:
        import torch
        from unsloth import FastModel
    except ImportError:
        raise ImportError("unsloth and torch are required to run the unsloth backend. Install them to use this backend.")

    print(f"Loading model/adapter via Unsloth: {model_path}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=model_path,
        max_seq_length=4096,
        load_in_4bit=True,  # 4-bit saves memory; set to False if you compiled a BF16 folder
    )
    FastModel.for_inference(model)
    
    # Unwrap tokenizer if using vision/processor wrapper
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    prompts = []
    for item in items:
        # Reconstruct standard gemma 4 chat template structure
        msgs = format_messages(system_prompt, item)
        prompt = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True  # Important: exposes Gemma 4 native thinking channels
        )
        prompts.append(prompt)
        
    print(f"Running inference on GPU (Batch size: 8)...")
    gens = []
    batch_size = 8
    
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        inputs = tokenizer(text=chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False  # Greedy decoding
            )
        new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
        gens.extend(tok.decode(row, skip_special_tokens=True) for row in new_tokens)
        print(f"  Processed {min(i + batch_size, len(prompts))}/{len(prompts)} items", flush=True)
        
    return gens


def build_report(findings, title, model_label, show_thinking=True):
    """Builds a structured Markdown report classifying all flagged anomalies."""
    category_titles = {
        "qoe": "Quality of Earnings (QoE)",
        "nwc": "Net Working Capital (NWC)",
        "indebtedness": "Indebtedness",
        "risk": "Risk",
    }
    
    lines = [f"# FDD Triage Report — {title}", f"_Inference Engine: {model_label}_", ""]
    
    flagged = [f for f in findings if f["categories"] and f["categories"] != ["none"]]
    followup = [f for f in findings if not f["categories"] or f["categories"] == ["none"]]
    
    lines.append(f"_{len(findings)} passages screened · {len(flagged)} flagged · {len(followup)} flagged as insufficient information_\n")

    for cat, cat_title in category_titles.items():
        bucket = [f for f in flagged if cat in f["categories"]]
        if not bucket:
            continue
        lines.append(f"## {cat_title} ({len(bucket)})\n")
        for f in bucket:
            stmt = ", ".join(f["statement"]).upper() or "-"
            lines.append(f"### {f['source']}")
            lines.append(f"**Affected Statements:** {stmt}  ")
            lines.append(f"**Target Passage:**")
            lines.append(f"> {f['context']}\n")
            if show_thinking and f.get("reasoning"):
                lines.append(f"**Thinking Process:**")
                lines.append(f"<details><summary>Click to expand</summary>\n\n{f['reasoning']}\n\n</details>\n")
            lines.append(f"**Implications & Buyer Recommendations:**")
            lines.append(f"{f['answer'] or '(no answer produced)'}\n")

    if followup:
        lines.append(f"## Insufficient Information — Questions for Management ({len(followup)})\n")
        for f in followup:
            lines.append(f"### {f['source']}")
            lines.append(f"**Target Passage:**")
            lines.append(f"> {f['context']}\n")
            if show_thinking and f.get("reasoning"):
                lines.append(f"**Thinking Process:**")
                lines.append(f"<details><summary>Click to expand</summary>\n\n{f['reasoning']}\n\n</details>\n")
            lines.append(f"**Management Questions / Findings:**")
            lines.append(f"{f['answer'] or '(no answer produced)'}\n")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Standalone FDD Analyst screening companion.")
    ap.add_argument("--pdf", required=True, help="Path to financial PDF filing (10-K, 10-Q, transcript).")
    ap.add_argument("--backend", choices=["ollama", "llamacpp", "unsloth"], default="ollama",
                    help="Inference engine backend. Default is 'ollama'.")
    
    # Ollama Backend parameters
    ap.add_argument("--ollama-model", default="apardesi/fdd-analyst-gemma4", 
                    help="Name of the model registered in your local Ollama server.")
    ap.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama local server address.")
    
    # GGUF / Unsloth Backend parameters
    ap.add_argument("--model-path", default=None, 
                    help="Path to local GGUF file (for llamacpp) or Hugging Face model directory (for unsloth).")
    ap.add_argument("--clip-path", default=None, 
                    help="Path to vision projector GGUF (only for llamacpp multimodal support).")
    
    # Formatting and parsing parameters
    ap.add_argument("--report", default=None, help="Output markdown report file name.")
    ap.add_argument("--out-jsonl", default=None, help="Output JSONL containing all raw classifications.")
    ap.add_argument("--pages", default=None, help="Pages to process, e.g. '3-20' or '5,8,12'. Default is all pages.")
    ap.add_argument("--max-words", type=int, default=300, help="Max words per chunk split (default 300).")
    ap.add_argument("--max-new-tokens", type=int, default=768, help="Max output tokens generated per item (default 768).")
    ap.add_argument("--no-filter", action="store_true", help="Keep and analyze all pages, disabling keywords filter.")
    ap.add_argument("--no-think", action="store_true", help="Do not include the model's internal thinking process in the Markdown report.")
    ap.add_argument("--max-items", type=int, default=0, help="Cap maximum items analyzed (0 = no cap).")
    
    args = ap.parse_args()

    # Inputs validation
    if args.backend in ["llamacpp", "unsloth"] and not args.model_path:
        ap.error(f"--backend {args.backend} requires setting --model-path")

    if not os.path.exists(args.pdf):
        ap.error(f"PDF file not found: {args.pdf}")

    # Chunk PDF
    items = pdf_to_items(
        pdf_path=args.pdf, 
        question=DEFAULT_QUESTION, 
        max_words=args.max_words, 
        do_filter=not args.no_filter, 
        max_items=args.max_items, 
        pages=args.pages
    )

    if not items:
        print("No diligence-relevant items found to analyze. Check page selections or try running with --no-filter.")
        return

    # Run Backend Inference
    model_label = args.ollama_model if args.backend == "ollama" else os.path.basename(args.model_path)
    print(f"Running inference on {len(items)} items using backend: {args.backend}...")
    
    if args.backend == "ollama":
        gens = run_ollama(items, args.ollama_model, args.ollama_url, args.max_new_tokens, DEFAULT_SYSTEM_PROMPT)
    elif args.backend == "llamacpp":
        gens = run_llamacpp(items, args.model_path, args.clip_path, args.max_new_tokens, DEFAULT_SYSTEM_PROMPT)
    elif args.backend == "unsloth":
        gens = run_unsloth(items, args.model_path, args.max_new_tokens, DEFAULT_SYSTEM_PROMPT)

    # Process and classify model outputs
    findings = []
    for item, gen in zip(items, gens):
        reasoning, pred, answer = split_output(gen)
        findings.append({
            "id": item["id"],
            "source": item["source"],
            "context": item["context"],
            "question": item["question"],
            "statement": pred["statement"],
            "categories": pred["categories"],
            "reasoning": reasoning,
            "answer": answer,
            "raw_output": gen
        })

    # Save outputs
    file_stem = os.path.splitext(os.path.basename(args.pdf))[0]
    out_jsonl = args.out_jsonl or f"{file_stem}_findings.jsonl"
    report_path = args.report or f"{file_stem}_diligence_report.md"

    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for f in findings:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(build_report(findings, os.path.basename(args.pdf), model_label, show_thinking=not args.no_think))

    print(f"\nProcessing Complete!")
    print(f"  -> Raw classifications JSONL: {out_jsonl}")
    print(f"  -> Markdown Diligence Report:  {report_path}")


if __name__ == "__main__":
    main()
