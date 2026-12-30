"""Lost in the Middle pilot: real NaturalQuestions, 20 documents, Gemini models.

Set GEMINI_API_KEY, then: python gemini_pilot/run.py [--questions 40]
Replies are saved as they arrive, and a rerun only requests what is missing.
Data, prompt wording and "answer appears in reply" scoring follow
github.com/nelson-liu/lost-in-the-middle.
"""
import argparse, gzip, http.client, json, os, random, re, string, threading, time
import urllib.error, urllib.request
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
SLOTS = {"first": 0, "middle": 9, "last": 19}
CONDITIONS = [*SLOTS, "no_documents"]
SECONDS_BETWEEN_CALLS = 4.3
# Added after a trial run: long replies hit the 100-token cap before reaching the answer.
SHORT = "Reply with only the answer, in as few words as possible."
lock = threading.Lock()


def load(n):
    data = {}
    for name, slot in SLOTS.items():
        with gzip.open(HERE / f"data/nq-open-20_total_documents_gold_at_{slot}.jsonl.gz", "rt", encoding="utf-8") as f:
            data[name] = [json.loads(line) for line in f]
    ids = random.Random(42).sample(range(len(data["first"])), n)
    others = lambda r: [(c["title"], c["text"]) for c in r["ctxs"] if not c["isgold"]]
    for i in ids:  # only the answer document may move
        base = data["first"][i]
        for name, slot in SLOTS.items():
            r = data[name][i]
            assert r["question"] == base["question"] and others(r) == others(base)
            assert [k for k, c in enumerate(r["ctxs"]) if c["isgold"]] == [slot]
    return data, ids


def make_prompt(row, condition):
    if condition == "no_documents":
        return f"Write a high-quality answer for the given question. {SHORT}\n\nQuestion: {row['question']}\nAnswer:"
    docs = "\n".join(f"Document [{i}](Title: {c['title']}) {c['text']}" for i, c in enumerate(row["ctxs"], 1))
    return ("Write a high-quality answer for the given question using only the provided search results "
            f"(some of which might be irrelevant). {SHORT}\n\n{docs}\n\nQuestion: {row['question']}\nAnswer:")


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def is_correct(reply, answers):
    return any(normalize(a) in normalize(reply) for a in answers)


def ask(model, prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 100,
                                 "thinkingConfig": {"thinkingLevel": "minimal"}}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(req, timeout=30) as resp:
        d = json.load(resp)
    cand = d["candidates"][0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    return text, cand.get("finishReason"), d.get("usageMetadata", {}).get("promptTokenCount")


def worker(model, data, ids, done, out):
    failures = 0
    for i in ids:
        for cond in CONDITIONS:
            if (model, i, cond) in done:
                continue
            row = data["first" if cond == "no_documents" else cond][i]
            while True:
                started = time.time()
                try:
                    reply, finish, tokens = ask(model, make_prompt(row, cond))
                    failures = 0  # only failures in a row count towards stopping
                    break
                except urllib.error.HTTPError as e:
                    msg = e.read().decode("utf-8", "replace")
                    failures += 1
                    print(model, "HTTP", e.code, re.findall(r'"quotaId": "([^"]+)"', msg) or msg[:200], flush=True)
                    if "PerDay" in msg or e.code not in (429, 500, 503) or failures > 8:
                        print(model, "STOPPED", flush=True)
                        return
                    wait = re.search(r'"retryDelay": "(\d+)', msg)
                    time.sleep(int(wait.group(1)) + 2 if wait else 20)
                except (OSError, http.client.HTTPException) as e:  # timeouts, resets, no network
                    failures += 1
                    print(model, "network", e, flush=True)
                    if failures > 8:
                        return
                    time.sleep(10)
            rec = dict(model=model, id=i, condition=cond, question=row["question"], answers=row["answers"],
                       reply=reply, finish=finish, prompt_tokens=tokens)
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            time.sleep(max(0, SECONDS_BETWEEN_CALLS - (time.time() - started)))


def summarize(path):
    recs = [json.loads(line) for line in path.open(encoding="utf-8")]
    result = {}
    for model in MODELS:
        ok = {(r["id"], r["condition"]): is_correct(r["reply"], r["answers"]) for r in recs if r["model"] == model}
        full = [i for i in sorted({i for i, _ in ok}) if all((i, c) in ok for c in CONDITIONS)]
        res = {"complete_questions": len(full), "correct": {c: sum(ok[i, c] for i in full) for c in CONDITIONS}}
        for a, b in (("first", "middle"), ("last", "middle"), ("first", "last")):
            gain = sum(ok[i, a] > ok[i, b] for i in full)
            loss = sum(ok[i, a] < ok[i, b] for i in full)
            n = gain + loss
            p = min(1, 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n) if n else 1
            res[f"{a}_vs_{b}"] = dict(only_first_named_right=gain, only_second_named_right=loss, p=round(p, 4))
        mine = [r for r in recs if r["model"] == model]
        res["finish_reasons"] = {f: sum(r["finish"] == f for r in mine) for f in {r["finish"] for r in mine}}
        res["max_prompt_tokens"] = max((r["prompt_tokens"] or 0 for r in mine), default=0)
        result[model] = res
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=40)
    args = ap.parse_args()
    assert is_correct("It was the Oak-Street!", ["oakstreet"]) and not is_correct("Paris", ["Rome"])
    data, ids = load(args.questions)
    path = HERE / "replies.jsonl"
    done = set()
    if path.exists():
        done = {(r["model"], r["id"], r["condition"]) for r in map(json.loads, path.open(encoding="utf-8"))}
    with path.open("a", encoding="utf-8") as out:
        threads = [threading.Thread(target=worker, args=(m, data, ids, done, out)) for m in MODELS]
        [t.start() for t in threads]
        [t.join() for t in threads]
    summary = summarize(path)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
