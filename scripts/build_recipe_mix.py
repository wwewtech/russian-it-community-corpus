"""Build the recipe-v2 SFT mixture: technical QA + code + general + balanced MCQ.

Motivation (2026-12-20): the published adapters lose capability against their
bases on RuMMLU (135M 26.0% -> 0.0%, 1.7B 56.0% -> 6.0%) and HumanEval
(1.7B 20.0% -> 0.0%). The corpus is chat continuation with 26.7% placeholders;
it never teaches "answer the question with a single letter" and contains almost
no code. This builder creates a mixed SFT set targeting those gaps:

* **MMLU_ru** (dev + validation splits only, never test): 4-option Russian
  multiple-choice with an even answer-letter distribution, teaching the exact
  prompt -> single-letter format on questions unrelated to RuMMLU CS.
* **cloze MCQ** derived from the trainable corpus (``scripts/build_mc_supplement.py``):
  domain wording with balanced A-D answers.
* **technical QA** from Den4ikAI/russian_instructions_2 (MIT): Russian answers
  about Python, SQL, Linux, Docker, etc.
* **code** from Den4ikAI/russian_code_qa (MIT) and Magicoder-OSS-Instruct-75K
  (MIT, Python subset): question -> working code.
* **general** (RU: russian_instructions_2 non-technical; EN: smol-smoltalk
  Apache-2.0): anti-forgetting mixture.
* **corpus clean subset**: dialogues with a low placeholder share and a
  question-like last user turn, preserving domain style.

Every source row is filtered before admission:

1. 8-word-shingle overlap with the benchmark prompts/options (RuMMLU CS and
   HumanEval prompt + test) is rejected;
2. rows mentioning any HumanEval entry point are rejected;
3. the full chat-template render must fit ``--max-tokens`` so the trainer's
   target-aware truncation cannot cut away the question (a truncated 1-turn
   row would train the model to answer nothing);
4. zelkame/ru-stackoverflow HTML is converted to Markdown; machine-translation
   artefacts in russian_instructions_2 are dropped.

The last 1,000 original corpus rows are appended unchanged as the canonical
holdout so ``--holdout-tail 1000`` reserves exactly them.

The manifest (``reports/recipe_mix_manifest.json``) records per-source row
counts, exclusions, the decontamination rule and SHA-256 of the output file.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from ricc.evaluation.academic_benchmark_data import HUMANEVAL_TASKS, RUMMLU_CS_QUESTIONS  # noqa: E402
from ricc.exporter.jsonl_exporter import SYSTEM_PROMPT_DEFAULT  # noqa: E402
from ricc.taxonomy.tagger import TechnicalTagger  # noqa: E402

SYS_RU = SYSTEM_PROMPT_DEFAULT
SYS_EN = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
CODE_TAG_RE = re.compile(r"<code>(.*?)</code>", re.DOTALL)
ANY_TAG_RE = re.compile(r"<[^>]+>")

# Machine-translation artefacts observed in russian_instructions_2 code answers.
TRANSLATION_ARTEFACTS = (
    "импортировать",
    "определение ",
    "возврат ",
    "для элемента",
    "функция python",
    "функцию python",
)

CORPUS = Path("dataset_output/jsonl/sft_openai_messages.jsonl")


def tokens(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text)]


def shingles(toks: list[str], k: int = 8) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + k]) for i in range(max(0, len(toks) - k + 1))}


class Decontaminator:
    """Reject rows that share an 8-gram with benchmark text or name a HumanEval task."""

    def __init__(self, k: int = 8) -> None:
        self.k = k
        self.entry_points = {str(t["entry_point"]) for t in HUMANEVAL_TASKS}
        grams: set[tuple[str, ...]] = set()
        for task in HUMANEVAL_TASKS:
            grams |= shingles(tokens(str(task["prompt"])), k)
            grams |= shingles(tokens(str(task["test"])), k)
        for q in RUMMLU_CS_QUESTIONS:
            grams |= shingles(tokens(str(q["question"]) + " " + " ".join(str(o) for o in q["options"])), k)
        self.grams = grams

    def is_clean(self, text: str) -> bool:
        if any(ep in text for ep in self.entry_points):
            return False
        return not (shingles(tokens(text), self.k) & self.grams)


def clean_html(text: str) -> str:
    """Convert the ru-stackoverflow ``<code>`` markup to Markdown inline code."""
    text = CODE_TAG_RE.sub(lambda m: "`" + html.unescape(m.group(1)).strip() + "`", text)
    text = ANY_TAG_RE.sub("", text)
    return html.unescape(text).strip()


def render_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    """Tokens of the full chat-template render (the trainer's sequence length)."""
    from ricc.ml_runtime import render_chat_prompt

    text = render_chat_prompt(tokenizer, messages, add_generation_prompt=False)
    return len(tokenizer(text, truncation=False, padding=False)["input_ids"])


def dialogue(user: str, assistant: str, *, system: str = SYS_RU) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def mc_user(question: str, options: list[str]) -> str:
    return (
        f"Вопрос: {question}\nВарианты ответа:\n"
        + "\n".join(f"{'ABCD'[i]}) {opt}" for i, opt in enumerate(options))
        + "\nУкажи только одну букву правильного ответа (A, B, C или D):"
    )


def _admit(
    messages: list[dict[str, str]],
    *,
    guard: Decontaminator,
    tokenizer: Any,
    max_tokens: int,
) -> bool:
    text = " ".join(str(m["content"]) for m in messages)
    if not guard.is_clean(text):
        return False
    return render_tokens(tokenizer, messages) <= max_tokens


def load_mmlu_ru(guard: Decontaminator, tokenizer: Any, max_tokens: int) -> tuple[list[list[dict[str, str]]], int]:
    """MMLU_ru dev+validation (never test): balanced 4-option Russian MCQ."""
    import pandas as pd

    info = HfApi().dataset_info("OVHaiLLM/MMLU_ru", files_metadata=True)
    rows: list[list[dict[str, str]]] = []
    seen = 0
    for f in info.siblings or []:
        parts = f.rfilename.split("/")
        if not f.rfilename.endswith("data.parquet") or len(parts) < 2 or parts[1] not in ("dev", "validation"):
            continue
        path = hf_hub_download(repo_id="OVHaiLLM/MMLU_ru", filename=f.rfilename, repo_type="dataset")
        df = pd.read_parquet(path)
        for _, r in df.iterrows():
            seen += 1
            question = str(r["question_ru"]).strip()
            choices = [str(c).strip() for c in r["choices_ru"]]
            if len(choices) != 4 or not question:
                continue
            answer = "ABCD"[int(r["answer"])]
            messages = dialogue(mc_user(question, choices), answer)
            if _admit(messages, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
                rows.append(messages)
    return rows, seen


def load_mmlu_ru_test_tech() -> list[tuple[str, list[str], str, str]]:
    """MMLU_ru test split for the independent technical control (never trained on)."""
    import pandas as pd

    tech = (
        "college_computer_science",
        "high_school_computer_science",
        "computer_security",
        "machine_learning",
        "electrical_engineering",
        "college_mathematics",
        "high_school_statistics",
        "college_physics",
        "high_school_physics",
        "college_chemistry",
    )
    info = HfApi().dataset_info("OVHaiLLM/MMLU_ru", files_metadata=True)
    out: list[tuple[str, list[str], str, str]] = []
    for f in info.siblings or []:
        parts = f.rfilename.split("/")
        if not f.rfilename.endswith("data.parquet") or len(parts) < 2 or parts[0] not in tech or parts[1] != "test":
            continue
        df = pd.read_parquet(hf_hub_download(repo_id="OVHaiLLM/MMLU_ru", filename=f.rfilename, repo_type="dataset"))
        for _, r in df.iterrows():
            choices = [str(c).strip() for c in r["choices_ru"]]
            if len(choices) != 4:
                continue
            out.append((str(r["question_ru"]).strip(), choices, "ABCD"[int(r["answer"])], parts[0]))
    return out


def load_ru_instruct2(
    guard: Decontaminator, tokenizer: Any, max_tokens: int, tagger: TechnicalTagger
) -> tuple[list[list[dict[str, str]]], list[list[dict[str, str]]], int]:
    """russian_instructions_2 (MIT): split into technical and general pools."""
    p = hf_hub_download(repo_id="Den4ikAI/russian_instructions_2", filename="dataset.jsonl", repo_type="dataset")
    tech: list[list[dict[str, str]]] = []
    general: list[list[dict[str, str]]] = []
    seen = 0
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            seen += 1
            r = json.loads(line)
            q, a = str(r.get("question", "")).strip(), str(r.get("answer", "")).strip()
            if len(q) < 15 or len(a) < 80:
                continue
            low = a.lower()
            if any(b in low for b in TRANSLATION_ARTEFACTS) or "```" in a or "def " in a:
                continue
            messages = dialogue(q, a)
            if not _admit(messages, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
                continue
            if tagger.extract_tags(q + " " + a):
                tech.append(messages)
            elif len(a) <= 1500:
                general.append(messages)
    return tech, general, seen


def load_code_qa(guard: Decontaminator, tokenizer: Any, max_tokens: int) -> tuple[list[list[dict[str, str]]], int]:
    """Den4ikAI/russian_code_qa (MIT): Russian question -> Python snippet."""
    p = hf_hub_download(repo_id="Den4ikAI/russian_code_qa", filename="dataset.jsonl", repo_type="dataset")
    rows: list[list[dict[str, str]]] = []
    seen = 0
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            seen += 1
            r = json.loads(line)
            q, code = str(r.get("question", "")).strip(), str(r.get("code", "")).strip()
            if len(q) < 15 or len(code) < 80:
                continue
            messages = dialogue(q, "```python\n" + code + "\n```")
            if _admit(messages, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
                rows.append(messages)
    return rows, seen


def load_magicoder(guard: Decontaminator, tokenizer: Any, max_tokens: int) -> tuple[list[list[dict[str, str]]], int]:
    """Magicoder-OSS-Instruct-75K (MIT), Python subset."""
    p = hf_hub_download(
        repo_id="ise-uiuc/Magicoder-OSS-Instruct-75K",
        filename="data-oss_instruct-decontaminated.jsonl",
        repo_type="dataset",
    )
    rows: list[list[dict[str, str]]] = []
    seen = 0
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("lang") != "python":
                continue
            seen += 1
            prob, sol = str(r.get("problem", "")).strip(), str(r.get("solution", "")).strip()
            if len(prob) < 60 or len(sol) < 80:
                continue
            messages = dialogue(prob, sol, system=SYS_EN)
            if _admit(messages, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
                rows.append(messages)
    return rows, seen


def load_zelkame(guard: Decontaminator, tokenizer: Any, max_tokens: int) -> tuple[list[list[dict[str, str]]], int]:
    """zelkame/ru-stackoverflow-py (MIT): Russian Python Q&A."""
    p = hf_hub_download(repo_id="zelkame/ru-stackoverflow-py", filename="2.jsonl", repo_type="dataset")
    rows: list[list[dict[str, str]]] = []
    seen = 0
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            seen += 1
            r = json.loads(line)
            q, a = clean_html(str(r.get("вопрос", ""))), clean_html(str(r.get("ответ", "")))
            if len(q) < 20 or len(a) < 80:
                continue
            messages = dialogue(q, a)
            if _admit(messages, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
                rows.append(messages)
    return rows, seen


def load_smoltalk(
    guard: Decontaminator, tokenizer: Any, max_tokens: int, scan: int = 30000
) -> tuple[list[list[dict[str, str]]], int]:
    """smol-smoltalk (Apache-2.0): English general instruction data."""
    from datasets import load_dataset

    rows: list[list[dict[str, str]]] = []
    seen = 0
    it = iter(load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True))
    for _ in range(scan):
        r = next(it)
        seen += 1
        msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in r["messages"]]
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        roles = {m["role"] for m in msgs}
        if "system" not in roles:
            msgs = [{"role": "system", "content": SYS_EN}] + msgs
        if any(m["role"] not in ("system", "user", "assistant") for m in msgs):
            continue
        if _admit(msgs, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
            rows.append(msgs)
    return rows, seen


def load_corpus_clean(
    guard: Decontaminator, tokenizer: Any, max_tokens: int, holdout_tail: int
) -> tuple[list[list[dict[str, str]]], int, list[dict[str, Any]]]:
    """Trainable corpus prefix: low placeholder share, question-like last user turn."""
    rows: list[list[dict[str, str]]] = []
    seen = 0
    holdout: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_rows.append(json.loads(line))
    trainable = all_rows[: len(all_rows) - holdout_tail] if holdout_tail else all_rows
    holdout = all_rows[len(all_rows) - holdout_tail :] if holdout_tail else []
    for row in trainable:
        seen += 1
        ms = row.get("messages", [])
        if not ms or ms[0].get("role") != "system":
            continue
        user_turns = [m for m in ms if m.get("role") == "user"]
        assistant_turns = [m for m in ms if m.get("role") == "assistant"]
        if not user_turns or not assistant_turns:
            continue
        last_user = str(user_turns[-1].get("content", "")).strip()
        if not last_user.endswith("?"):
            continue
        target_text = " ".join(str(m.get("content", "")) for m in assistant_turns)
        words = target_text.split()
        if not words:
            continue
        placeholder_share = target_text.count("[PERSON_REDACTED]") / len(words) * 100
        if placeholder_share > 15.0:
            continue
        if not _admit(ms, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
            continue
        rows.append([{"role": str(m["role"]), "content": str(m["content"])} for m in ms])
    return rows, seen, holdout


def load_cloze(
    guard: Decontaminator, tokenizer: Any, max_tokens: int, count: int, seed: int
) -> list[list[dict[str, str]]]:
    """Balanced cloze MCQ from the trainable corpus (scripts/build_mc_supplement.py)."""
    from scripts.build_mc_supplement import build_mc_examples

    all_rows = [json.loads(line) for line in CORPUS.open(encoding="utf-8") if line.strip()]
    pool = all_rows[:-1000] if len(all_rows) > 1000 else all_rows
    examples = build_mc_examples(pool, count=count * 2, seed=seed)
    rows: list[list[dict[str, str]]] = []
    for ex in examples:
        msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in ex["messages"]]
        if _admit(msgs, guard=guard, tokenizer=tokenizer, max_tokens=max_tokens):
            rows.append(msgs)
            if len(rows) >= count:
                break
    return rows


def build(args: argparse.Namespace) -> dict[str, Any]:
    from ricc.ml_runtime import load_tokenizer_and_base_model

    tokenizer, _ = load_tokenizer_and_base_model(args.tokenizer_model, disable_kv_cache=True)
    guard = Decontaminator(k=8)
    tagger = TechnicalTagger()
    max_tokens = args.max_tokens

    pools: dict[str, list[list[dict[str, str]]]] = {}
    stats: dict[str, Any] = {}

    print("[1/8] corpus clean subset ...", flush=True)
    corpus_rows, corpus_seen, holdout_rows = load_corpus_clean(guard, tokenizer, max_tokens, args.holdout_tail)
    pools["corpus_clean"] = corpus_rows
    stats["corpus_clean"] = {"seen": corpus_seen, "admitted": len(corpus_rows)}

    print("[2/8] russian_instructions_2 ...", flush=True)
    ri2_tech, ri2_general, ri2_seen = load_ru_instruct2(guard, tokenizer, max_tokens, tagger)
    pools["ri2_tech"] = ri2_tech
    pools["ri2_general"] = ri2_general
    stats["ri2_tech"] = {"seen": ri2_seen, "admitted": len(ri2_tech)}
    stats["ri2_general"] = {"seen": ri2_seen, "admitted": len(ri2_general)}

    print("[3/8] MMLU_ru dev+val ...", flush=True)
    mmlu_rows, mmlu_seen = load_mmlu_ru(guard, tokenizer, max_tokens)
    pools["mmlu_ru"] = mmlu_rows
    stats["mmlu_ru"] = {"seen": mmlu_seen, "admitted": len(mmlu_rows)}

    print("[4/8] russian_code_qa ...", flush=True)
    code_qa, code_qa_seen = load_code_qa(guard, tokenizer, max_tokens)
    pools["russian_code_qa"] = code_qa
    stats["russian_code_qa"] = {"seen": code_qa_seen, "admitted": len(code_qa)}

    print("[5/8] Magicoder python ...", flush=True)
    magicoder, magicoder_seen = load_magicoder(guard, tokenizer, max_tokens)
    pools["magicoder"] = magicoder
    stats["magicoder"] = {"seen": magicoder_seen, "admitted": len(magicoder)}

    print("[6/8] zelkame ru-stackoverflow-py ...", flush=True)
    zelkame, zelkame_seen = load_zelkame(guard, tokenizer, max_tokens)
    pools["zelkame"] = zelkame
    stats["zelkame"] = {"seen": zelkame_seen, "admitted": len(zelkame)}

    print("[7/8] smol-smoltalk ...", flush=True)
    smoltalk, smoltalk_seen = load_smoltalk(guard, tokenizer, max_tokens, scan=args.smoltalk_scan)
    pools["smoltalk"] = smoltalk
    stats["smoltalk"] = {"seen": smoltalk_seen, "admitted": len(smoltalk)}

    print("[8/8] cloze MCQ from corpus ...", flush=True)
    cloze = load_cloze(guard, tokenizer, max_tokens, count=args.cloze_count, seed=args.seed)
    pools["cloze_mc"] = cloze
    stats["cloze_mc"] = {"admitted": len(cloze)}

    # Target counts per source (train part).
    rng = random.Random(args.seed)
    selected: list[list[dict[str, str]]] = []
    composition: dict[str, int] = {}
    for name, target in args.quota.items():
        pool = pools.get(name, [])
        if not pool:
            composition[name] = 0
            continue
        take = min(target, len(pool))
        chosen = rng.sample(pool, take) if take < len(pool) else list(pool)
        selected.extend(chosen)
        composition[name] = take
    rng.shuffle(selected)

    holdout_messages = [
        [{"role": str(m["role"]), "content": str(m["content"])} for m in row.get("messages", [])]
        for row in holdout_rows
    ]
    total_train = len(selected)
    total = total_train + len(holdout_messages)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for msgs in selected:
            fh.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
        for msgs in holdout_messages:
            fh.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    api = HfApi()
    revisions: dict[str, str] = {}
    for ds_id in (
        "OVHaiLLM/MMLU_ru",
        "Den4ikAI/russian_instructions_2",
        "Den4ikAI/russian_code_qa",
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "zelkame/ru-stackoverflow-py",
        "HuggingFaceTB/smol-smoltalk",
    ):
        try:
            revisions[ds_id] = str(api.dataset_info(ds_id).sha or "")
        except Exception:  # noqa: BLE001 - provenance is best-effort offline
            revisions[ds_id] = "unresolved"
    manifest = {
        "schema_version": 1,
        "name": "recipe-v2 SFT mixture",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "generated_by": "scripts/build_recipe_mix.py",
        "out": str(out_path),
        "sha256": sha,
        "seed": args.seed,
        "max_tokens": max_tokens,
        "holdout_tail": args.holdout_tail,
        "total_rows": total,
        "train_rows": total_train,
        "holdout_rows": len(holdout_messages),
        "decontamination": "8-word-shingle overlap with RuMMLU CS (question+options) and HumanEval (prompt+test); HumanEval entry points rejected",
        "filters": {
            "max_tokens": "full chat-template render <= max_tokens so the question survives truncation",
            "corpus_clean": "last user turn ends with '?'; assistant placeholder share <= 15%; system role present",
            "ri2": "translation artefacts dropped; technical = TechnicalTagger tag; general = untagged, <=1500 chars",
            "zelkame": "HTML <code> -> Markdown; q>=20 chars, a>=80 chars",
            "mmlu_ru": "dev+validation only (test never trained on); 4 options",
        },
        "composition_train": composition,
        "source_stats": stats,
        "dataset_revisions": revisions,
        "sources": {
            "Den4ikAI/russian_instructions_2": {
                "license": "mit",
                "url": "https://huggingface.co/datasets/Den4ikAI/russian_instructions_2",
            },
            "OVHaiLLM/MMLU_ru": {
                "license": "not declared in dataset card",
                "url": "https://huggingface.co/datasets/OVHaiLLM/MMLU_ru",
                "note": "research experiment only; dev/validation splits; no test rows; do not publish without licence clarification",
            },
            "Den4ikAI/russian_code_qa": {
                "license": "mit",
                "url": "https://huggingface.co/datasets/Den4ikAI/russian_code_qa",
            },
            "ise-uiuc/Magicoder-OSS-Instruct-75K": {
                "license": "mit",
                "url": "https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K",
            },
            "zelkame/ru-stackoverflow-py": {
                "license": "mit",
                "url": "https://huggingface.co/datasets/zelkame/ru-stackoverflow-py",
            },
            "HuggingFaceTB/smol-smoltalk": {
                "license": "apache-2.0",
                "url": "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk",
            },
            "corpus": {"license": "MIT (project)", "url": "dataset_output/jsonl/sft_openai_messages.jsonl"},
        },
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"wrote {out_path} rows={total} (train={total_train}, holdout={len(holdout_messages)}) sha256={sha[:16]}",
        flush=True,
    )
    print("composition:", composition, flush=True)
    return manifest


DEFAULT_QUOTA = {
    "corpus_clean": 1200,
    "ri2_tech": 1500,
    "ri2_general": 1200,
    "mmlu_ru": 900,
    "cloze_mc": 800,
    "russian_code_qa": 1500,
    "magicoder": 800,
    "zelkame": 400,
    "smoltalk": 1000,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="logs/recipe_v2_mix.jsonl", help="output SFT JSONL")
    parser.add_argument("--manifest", default="reports/recipe_mix_manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--holdout-tail", type=int, default=1000)
    parser.add_argument("--tokenizer-model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--smoltalk-scan", type=int, default=30000)
    parser.add_argument("--cloze-count", type=int, default=800)
    parser.add_argument("--quota", type=json.loads, default=DEFAULT_QUOTA, help="JSON dict source -> target count")
    args = parser.parse_args(argv)
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
