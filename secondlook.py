"""SecondLook: Patram 1.5 reads twice; an answer is accepted only if both readings agree.

  python secondlook.py smoke                 load the model, time one question
  python secondlook.py eval [--answerable 60 --unanswerable 30]
  python secondlook.py replay                recompute results from cache, CPU only
  python secondlook.py app                   demo page, with a public share link
  python secondlook.py eval --ablation       adds two extra readings (reuses the cache)
  python secondlook.py own                   your documents, listed in my_docs.csv
  python secondlook.py replay --own          recompute those from their cache

On a single 16 GB GPU set LOAD_4BIT=1 (needs bitsandbytes).
"""
import argparse
import csv
import json
import math
import os
import random
import re
import time

MODEL_ID = "bharatgenai/Patram1.5-7B"
SKIP = 10  # first documents are for trying prompts, never scored

READ1 = ("{q}\nAnswer with only the value, as written on the page. "
         "If the page does not show it, answer NOT FOUND.")
READ2 = ('Find the text on this page that answers: "{q}"\nReply with only the exact characters '
         "as printed. If it is not on the page or cannot be read, answer NOT FOUND.")
QUALITY = "Is this page image blurred, tilted or hard to read? Answer CLEAR or POOR."


def not_found(text):
    return not text.strip() or bool(re.search(
        r"not found|i don.?t know|do not know|cannot (be )?(read|determin|answer)|unanswerable",
        text, re.I))


def norm(text):
    text = text.lower().strip()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[^\w.%/-]+", " ", text)
    return " ".join(t.strip(".-/") for t in text.split()).strip()


def decide(first, second):
    """Fixed rule, chosen before any test run."""
    a, b = not_found(first), not_found(second)
    if a and b:
        return "abstain"
    if a or b or norm(first) != norm(second):
        return "send_for_review"
    return "accept"


def baseline(first):
    return "abstain" if not_found(first) else "accept"


def anls(pred, answers):
    def sim(a, b):
        if not a or not b:
            return float(a == b)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return 1 - prev[-1] / max(len(a), len(b))
    best = max(sim(pred.lower().strip(), x.lower().strip()) for x in answers)
    return best if best >= 0.5 else 0.0


def degrade(image, seed):
    from PIL import Image, ImageFilter
    rng = random.Random(seed)
    w, h = image.size
    small = image.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR)
    out = small.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.2))).resize((w, h))
    return out.rotate(rng.uniform(-3, 3), fillcolor=(255, 255, 255), expand=True)


def enhance(image):
    from PIL import Image, ImageFilter, ImageOps
    w, h = image.size
    big = image.resize((int(w * 1.5), int(h * 1.5)), Image.LANCZOS)
    return ImageOps.autocontrast(big, cutoff=1).filter(ImageFilter.UnsharpMask(2, 120, 3))


def load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    token = os.environ["HF_TOKEN"]
    # T4 has no native bfloat16
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0) >= (8, 0) else torch.float16
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)
    extra = {}
    if os.environ.get("LOAD_4BIT"):
        from transformers import BitsAndBytesConfig
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["vision_tower", "vision_backbone", "image_pooling", "image_projector", "connector", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=dtype, device_map="auto", token=token,
        **extra
    ).eval()

    def ask(image, prompt, max_new_tokens=48):
        messages = [{"role": "user",
                     "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, images=[image.convert("RGB")],
                           return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return processor.post_process_image_text_to_text(new)[0].strip()

    return ask


def load_docs(count):
    """One question per distinct document, in dataset order (no hand picking)."""
    from datasets import load_dataset
    stream = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
    docs, seen = [], set()
    for row in stream:
        if row["docId"] in seen:
            continue
        seen.add(row["docId"])
        docs.append({"doc": str(row["docId"]), "question": row["question"],
                     "answers": list(row["answers"]), "image": row["image"].convert("RGB")})
        if len(docs) == count:
            return docs
    raise SystemExit(f"Only {len(docs)} documents available")


def build_items(docs, answerable, unanswerable):
    test = docs[SKIP:]
    items = []
    for n, doc in enumerate(test[:answerable + unanswerable]):
        asked, kind = doc, "answerable"
        if n >= answerable:
            # Question borrowed from another document: the right behaviour is not to answer
            asked, kind = test[(n + len(test) // 2) % len(test)], "unanswerable"
        items.append({"id": f"q{n:03d}", "doc": doc["doc"], "kind": kind, "degraded": n % 2 == 1,
                      "question": asked["question"],
                      "answers": asked["answers"] if kind == "answerable" else [],
                      "image": doc["image"]})
    return items


def read_cache(path="cache.jsonl"):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["key"]: r for r in map(json.loads, f)}


def reads_for(question, ablation=False):
    """name -> (use the enhanced image, prompt)"""
    reads = {"read1": (False, READ1.format(q=question)),
             "read2": (True, READ2.format(q=question)),
             "quality": (False, QUALITY)}
    if ablation:
        reads["image_only"] = (True, READ1.format(q=question))
        reads["prompt_only"] = (False, READ2.format(q=question))
    return reads


def cache_key(item, name, prompt):
    return f"{item['doc']}|{item['degraded']}|{name}|{prompt}"


def run_eval(items, ask, ablation=False, items_path="items.json", cache_path="cache.jsonl"):
    cache = read_cache(cache_path)
    with open(items_path, "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in i.items() if k != "image"} for i in items], f,
                  ensure_ascii=False, indent=1)
    with open(cache_path, "a", encoding="utf-8") as f:
        for n, item in enumerate(items, 1):
            page = degrade(item["image"], n) if item["degraded"] else item["image"]
            for name, (enhanced, prompt) in reads_for(item["question"], ablation).items():
                key = cache_key(item, name, prompt)
                if key not in cache:
                    start = time.time()
                    output = ask(enhance(page) if enhanced else page, prompt)
                    cache[key] = {"key": key, "output": output,
                                  "seconds": round(time.time() - start, 2)}
                    f.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
                    f.flush()
            print(f"{n}/{len(items)} done", flush=True)


def evaluate(items, cache):
    rows = []
    for item in items:
        out = {name: cache[cache_key(item, name, prompt)]
               for name, (_, prompt) in reads_for(item["question"]).items()}
        first, second = out["read1"]["output"], out["read2"]["output"]
        right = item["kind"] == "answerable" and norm(first) in {norm(a) for a in item["answers"]}
        row = {"id": item["id"], "kind": item["kind"], "degraded": item["degraded"],
               "question": item["question"], "answers": item["answers"],
               "read1": first, "read2": second, "right": right,
               "anls": anls(first, item["answers"]) if item["answers"] else None,
               "baseline": baseline(first), "secondlook": decide(first, second),
               "flagged_poor": "poor" in out["quality"]["output"].lower(),
               "seconds": sum(o["seconds"] for o in out.values())}
        for name, (_, prompt) in reads_for(item["question"], True).items():
            key = cache_key(item, name, prompt)
            if name in ("image_only", "prompt_only") and key in cache:
                row[name] = decide(first, cache[key]["output"])
        rows.append(row)
    return rows


def interval(part, whole, z=1.96):
    """95% Wilson interval, in percent."""
    p = part / whole
    mid = p + z * z / (2 * whole)
    half = z * math.sqrt(p * (1 - p) / whole + z * z / (4 * whole * whole))
    scale = 100 / (1 + z * z / whole)
    return max(0, scale * (mid - half)), min(100, scale * (mid + half))


def share(part, whole):
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "0/0"


def summarise(rows):
    result = {}
    for group, chosen in (("all", rows), ("clean", [r for r in rows if not r["degraded"]]),
                          ("degraded", [r for r in rows if r["degraded"]])):
        for method in ("baseline", "secondlook"):
            accepted = [r for r in chosen if r[method] == "accept"]
            unanswerable = [r for r in chosen if r["kind"] == "unanswerable"]
            wrong = sum(not r["right"] for r in accepted)
            silent = share(wrong, len(accepted))
            if accepted:
                silent += " 95%% CI %.0f-%.0f%%" % interval(wrong, len(accepted))
            result[f"{group} | {method}"] = {
                "silent errors among accepted": silent,
                "accepted": share(len(accepted), len(chosen)),
                "sent for review": share(
                    sum(r[method] == "send_for_review" for r in chosen), len(chosen)),
                "unanswerable not accepted": share(
                    sum(r[method] != "accept" for r in unanswerable), len(unanswerable)),
            }
    if rows and all("image_only" in r and "prompt_only" in r for r in rows):
        for label, method in (("image change only", "image_only"),
                              ("prompt change only", "prompt_only"),
                              ("both (SecondLook)", "secondlook")):
            accepted = [r for r in rows if r[method] == "accept"]
            result[f"ablation | {label}"] = {
                "silent errors among accepted": share(
                    sum(not r["right"] for r in accepted), len(accepted)),
                "accepted": share(len(accepted), len(rows))}
    for label, flag in (("clean", False), ("degraded", True)):
        chosen = [r for r in rows if r["degraded"] is flag]
        result[f"quality check flags {label} pages as POOR"] = share(
            sum(r["flagged_poor"] for r in chosen), len(chosen))
    answerable = [r for r in rows if r["kind"] == "answerable"]
    if answerable:
        result["mean ANLS, first reading"] = round(
            sum(r["anls"] for r in answerable) / len(answerable), 3)
    result["mean seconds per question"] = round(sum(r["seconds"] for r in rows) / len(rows), 1)
    return result


def write_results(rows, path="results.json"):
    result = summarise(rows)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": result, "rows": rows}, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, indent=2))


def load_own(path="my_docs.csv"):
    """Columns: image,question,answer. Leave answer empty if the page does not show it."""
    from PIL import Image, ImageOps
    folder = os.path.dirname(os.path.abspath(path))
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    items = []
    for n, row in enumerate(rows):
        answer = (row.get("answer") or "").strip()
        image = Image.open(os.path.join(folder, row["image"].strip()))
        items.append({"id": f"own{n:03d}", "doc": row["image"].strip(), "degraded": False,
                      "kind": "answerable" if answer else "unanswerable",
                      "question": row["question"].strip(),
                      "answers": [answer] if answer else [],
                      "image": ImageOps.exif_transpose(image).convert("RGB")})
    return items


MESSAGES = {"accept": "ACCEPT", "send_for_review": "SEND FOR REVIEW", "abstain": "ABSTAIN"}


def check(ask, image, question):
    first = ask(image, READ1.format(q=question))
    second = ask(enhance(image), READ2.format(q=question))
    return decide(first, second), first, second


def answer_one(ask, image, question):
    if image is None or not (question or "").strip():
        return "Upload a page and type a question.", "", "", None
    image = image.convert("RGB")
    status, first, second = check(ask, image, question)
    message = MESSAGES[status] + (f": {first}" if status == "accept" else "")
    if "poor" in ask(image, QUALITY).lower():
        message += "\nPage looks hard to read. Retake the photo if you can."
    return message, first, second, enhance(image)


def fill_fields(ask, image, names):
    fields = [x.strip() for x in (names or "").splitlines() if x.strip()][:12]
    if image is None or not fields:
        return [], None
    image = image.convert("RGB")
    table = []
    for field in fields:
        status, first, second = check(ask, image, f"What is the {field}?")
        table.append([field, first if status == "accept" else "", MESSAGES[status],
                      first, second])
    with open("fields.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["field", "accepted value", "status", "reading 1", "reading 2"])
        writer.writerows(table)
    return table, "fields.csv"


def build_app(ask):
    import gradio as gr

    one = gr.Interface(
        fn=lambda image, question: answer_one(ask, image, question),
        inputs=[gr.Image(type="pil", label="Document page"), gr.Textbox(label="Question")],
        outputs=[gr.Textbox(label="Decision"), gr.Textbox(label="First reading"),
                 gr.Textbox(label="Second reading"), gr.Image(label="Enhanced page")],
        description="An answer is accepted only when two readings by Patram 1.5 agree.")
    many = gr.Interface(
        fn=lambda image, names: fill_fields(ask, image, names),
        inputs=[gr.Image(type="pil", label="Document page"),
                gr.Textbox(label="Field names, one per line", lines=5,
                           placeholder="date\nreference number\ntotal amount")],
        outputs=[gr.Dataframe(headers=["field", "accepted value", "status",
                                       "reading 1", "reading 2"]),
                 gr.File(label="Download CSV")],
        description="Only accepted values are filled in. The rest are left for a person.")
    return gr.TabbedInterface([many, one], ["Fill fields", "Ask a question"],
                              title="SecondLook")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "eval", "replay", "app", "own"])
    parser.add_argument("--answerable", type=int, default=60)
    parser.add_argument("--unanswerable", type=int, default=30)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--own", action="store_true", help="replay the my_docs.csv run")
    args = parser.parse_args()
    own_files = {"items_path": "items_own.json", "cache_path": "cache_own.jsonl"}

    if args.mode == "replay":
        suffix = "_own" if args.own else ""
        with open(f"items{suffix}.json", encoding="utf-8") as f:
            items = json.load(f)
        write_results(evaluate(items, read_cache(f"cache{suffix}.jsonl")),
                      f"results{suffix}.json")
    elif args.mode == "app":
        build_app(load_model()).launch(share=True)
    elif args.mode == "own":
        items = load_own()
        run_eval(items, load_model(), **own_files)
        write_results(evaluate(items, read_cache("cache_own.jsonl")), "results_own.json")
    elif args.mode == "smoke":
        doc = load_docs(1)[0]
        ask = load_model()
        start = time.time()
        print("Q:", doc["question"], "| expected:", doc["answers"])
        print("Patram:", ask(doc["image"], READ1.format(q=doc["question"])))
        print(f"{time.time() - start:.1f} seconds for one call; eval makes 3 per question")
    else:
        docs = load_docs(SKIP + args.answerable + args.unanswerable)
        items = build_items(docs, args.answerable, args.unanswerable)
        run_eval(items, load_model(), args.ablation)
        write_results(evaluate(items, read_cache()))


if __name__ == "__main__":
    main()
