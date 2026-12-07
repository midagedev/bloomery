#!/usr/bin/env python3
"""labelscore-probe.py — does reading the label distribution beat generating the label? (round c1probe, 2026-12-07)

Modes (stdlib only, python 3.8+):
  prepare --out FILE            fetch klue/klue `ynat` from the Hugging Face datasets-server rows API and write the sample: 5 shots a
                                label from train and 200 label-balanced validation items (+3 warm-up items), all from one fixed seed.
  run --port P --data FILE --out DIR [--n N]
                                against a running bloomery-serve: arm G (chat, greedy, JSON-schema answer), arm S (the same prompt ids
                                plus the forced opening `{"label": "`, one token, top 100 logprobs), arm G again; writes DIR/items.jsonl,
                                DIR/summary.json and prints the report table. Order of the passes: G1, S, G2 (never interleaved: an item's
                                second arm would restore the first arm's saved state and its prompt_n would not be a bulk-job item).
  selftest                      the analysis functions against brute force and a hand case; no server, no network.

Nothing here is a speed claim: the ms are the server's own `timings`, printed as side readings.
"""
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SEED = 20261207
LABEL_NAMES = ["IT과학", "경제", "사회", "생활문화", "세계", "스포츠", "정치"]
PER_LABEL_ITEMS = [29, 29, 29, 29, 28, 28, 28]  # sums to 200
SHOTS_PER_LABEL = 5
N_WARM = 3
N_TRAIN, N_VAL = 45678, 9107
N_VAL_PAGES = 12
ROWS_URL = "https://datasets-server.huggingface.co/rows"
OPENING = '{"label": "'
TOP = 100
THINK_OFF = {"enable_thinking": False}


# ---------------------------------------------------------------------------------------------------------- data

def fetch_rows(split, offset, length=100):
    q = urllib.parse.urlencode(
        {"dataset": "klue/klue", "config": "ynat", "split": split, "offset": offset, "length": length}
    )
    last = None
    for attempt in range(8):
        try:
            time.sleep(1.2)  # the rows API answers 429 to a fast client
            with urllib.request.urlopen(f"{ROWS_URL}?{q}", timeout=60) as r:
                d = json.load(r)
            return [(x["row_idx"], x["row"]) for x in d["rows"]]
        except urllib.error.HTTPError as e:
            last = e
            time.sleep(float(e.headers.get("Retry-After") or 0) or 5.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            last = e
            time.sleep(2.0 * (attempt + 1))
    raise SystemExit(f"prepare: datasets-server rows {split} offset {offset} failed 8 times: {last}")


def prepare(out):
    rng = random.Random(SEED)
    # Whole splits would be 92 + 457 requests against a rate-limited API: 12 validation pages and 8 train pages, chosen by the seed, hold
    # ~170 and ~110 rows a label, enough for 29 items and 5 shots a label.
    vpages = list(range(0, N_VAL, 100))
    rng.shuffle(vpages)
    vpages = vpages[:N_VAL_PAGES]
    val = []
    for off in vpages:
        val += fetch_rows("validation", off)
    pages = list(range(0, N_TRAIN, 100))
    rng.shuffle(pages)
    train = []
    for off in pages[:8]:
        train += fetch_rows("train", off)
    val_titles = {r["title"] for _, r in val}
    by_label_train = {k: [] for k in range(7)}
    seen = set()
    for idx, r in train:
        if r["title"] in val_titles or r["title"] in seen:
            continue
        seen.add(r["title"])
        by_label_train[r["label"]].append((idx, r))
    shots = []
    for k in range(7):
        rows = by_label_train[k]
        rng.shuffle(rows)
        if len(rows) < SHOTS_PER_LABEL:
            raise SystemExit(f"prepare: label {k} has {len(rows)} train rows in the sampled pages")
        shots += [("train", idx, r) for idx, r in rows[:SHOTS_PER_LABEL]]
    rng.shuffle(shots)
    shot_titles = {s[2]["title"] for s in shots}
    by_label_val = {k: [] for k in range(7)}
    for idx, r in val:
        if r["title"] not in shot_titles:
            by_label_val[r["label"]].append((idx, r))
    items, warm = [], []
    for k in range(7):
        rows = by_label_val[k]
        if len(rows) < PER_LABEL_ITEMS[k] + 1:
            raise SystemExit(f"prepare: validation label {k} has {len(rows)} rows, need {PER_LABEL_ITEMS[k] + 1}")
        rng.shuffle(rows)
        items += [("validation", idx, r) for idx, r in rows[: PER_LABEL_ITEMS[k]]]
        warm.append(("validation", rows[PER_LABEL_ITEMS[k]][0], rows[PER_LABEL_ITEMS[k]][1]))
    rng.shuffle(items)
    rng.shuffle(warm)
    warm = warm[:N_WARM]

    def rec(t):
        return {"split": t[0], "row_idx": t[1], "guid": t[2]["guid"], "title": t[2]["title"], "gold": t[2]["label"]}

    data = {
        "source": "https://huggingface.co/datasets/klue/klue (config ynat) via datasets-server rows API",
        "seed": SEED,
        "labels": LABEL_NAMES,
        "validation_pages_offsets": vpages,
        "train_pages_offsets": pages[:8],
        "shots": [rec(t) for t in shots],
        "items": [rec(t) for t in items],
        "warm": [rec(t) for t in warm],
    }
    assert len(data["items"]) == sum(PER_LABEL_ITEMS) == 200
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    counts = [sum(1 for i in data["items"] if i["gold"] == k) for k in range(7)]
    print(f"prepare: {out} sha256 {hashlib.sha256(open(out, 'rb').read()).hexdigest()}; "
          f"{len(data['shots'])} shots, {len(data['items'])} items by label {counts}, {len(data['warm'])} warm-up")


# ---------------------------------------------------------------------------------------------------------- analysis

def argmax(v):
    return max(range(len(v)), key=lambda i: (v[i], -i))


def renorm(logprobs):
    """7 log-probabilities (None = outside the top 100) -> (probabilities summing to 1 over the present ones, raw mass)."""
    ex = [0.0 if lp is None else math.exp(lp) for lp in logprobs]
    mass = sum(ex)
    if mass <= 0:
        return [1.0 / len(ex)] * len(ex), 0.0
    return [e / mass for e in ex], mass


def margin(p):
    s = sorted(p, reverse=True)
    return s[0] - s[1]


def auroc(scores, positive):
    """P(score of a random positive > score of a random negative), ties half. `positive` is a list of bool."""
    pos = [s for s, y in zip(scores, positive) if y]
    neg = [s for s, y in zip(scores, positive) if not y]
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2 + 1  # mean 1-based rank of the tie block
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    rp = sum(ranks[i] for i, y in enumerate(positive) if y)
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 + 1) / 2) / (n1 * n0)


def bc_scores(prob_rows):
    """Batch Calibration (arXiv 2309.17249): bias_y = log(mean over the batch of p_y); score = log p_y - bias_y."""
    n, k = len(prob_rows), len(prob_rows[0])
    floor = 1e-12
    bias = [math.log(max(sum(r[y] for r in prob_rows) / n, floor)) for y in range(k)]
    return [[math.log(max(r[y], floor)) - bias[y] for y in range(k)] for r in prob_rows], bias


def meanlog_scores(prob_rows):
    """The other reading of 'mean log-prior': bias_y = mean over the batch of log p_y (reported beside BC, not the kill quantity)."""
    n, k = len(prob_rows), len(prob_rows[0])
    floor = 1e-12
    bias = [sum(math.log(max(r[y], floor)) for r in prob_rows) / n for y in range(k)]
    return [[math.log(max(r[y], floor)) - bias[y] for y in range(k)] for r in prob_rows], bias


def softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def top_conf_accuracy(margins, correct, keep=0.8):
    n = len(margins)
    k = int(round(n * keep))
    order = sorted(range(n), key=lambda i: (-margins[i], i))[:k]
    return sum(1 for i in order if correct[i]) / k, k


def sign_test_p(b, c):
    """Two-sided exact binomial p for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def analyse(items, g1, s, g2):
    """items: gold list; g1/g2: lists of label index or None; s: list of dicts with 'lp' (7 logprobs or None)."""
    n = len(items)
    gold = [i["gold"] for i in items]
    probs, masses = [], []
    for r in s:
        p, m = renorm(r["lp"])
        probs.append(p)
        masses.append(m)
    s_raw = [argmax(p) for p in probs]
    marg_raw = [margin(p) for p in probs]
    cal, bias = bc_scores(probs)
    s_cal = [argmax(c) for c in cal]
    cal_probs = [softmax(c) for c in cal]
    marg_cal = [margin(p) for p in cal_probs]
    ml, ml_bias = meanlog_scores(probs)
    s_ml = [argmax(c) for c in ml]
    acc = lambda pred: sum(1 for a, b in zip(pred, gold) if a == b) / n
    g_ok = [a == b for a, b in zip(g1, gold)]
    sraw_ok = [a == b for a, b in zip(s_raw, gold)]
    scal_ok = [a == b for a, b in zip(s_cal, gold)]
    b = sum(1 for x, y in zip(sraw_ok, g_ok) if x and not y)
    c = sum(1 for x, y in zip(sraw_ok, g_ok) if y and not x)
    bc_ = sum(1 for x, y in zip(scal_ok, g_ok) if x and not y)
    cc_ = sum(1 for x, y in zip(scal_ok, g_ok) if y and not x)
    top80_raw, k80 = top_conf_accuracy(marg_raw, sraw_ok)
    top80_cal, _ = top_conf_accuracy(marg_cal, scal_ok)
    out = {
        "n": n,
        "acc_G": acc(g1),
        "acc_G_second_pass": acc(g2),
        "acc_S_raw": acc(s_raw),
        "acc_S_calibrated_BC": acc(s_cal),
        "acc_S_calibrated_meanlog": acc(s_ml),
        "agree_G_vs_S_raw": sum(1 for a, b2 in zip(g1, s_raw) if a == b2) / n,
        "agree_G_vs_S_cal": sum(1 for a, b2 in zip(g1, s_cal) if a == b2) / n,
        "auroc_margin_raw_vs_S_raw_wrong": auroc([-m for m in marg_raw], [not x for x in sraw_ok]),
        "auroc_margin_cal_vs_S_cal_wrong": auroc([-m for m in marg_cal], [not x for x in scal_ok]),
        "n_S_raw_wrong": sum(1 for x in sraw_ok if not x),
        "n_S_cal_wrong": sum(1 for x in scal_ok if not x),
        "n_G_wrong": sum(1 for x in g_ok if not x),
        "acc_top80_S_raw_by_raw_margin": top80_raw,
        "acc_top80_S_cal_by_cal_margin": top80_cal,
        "top80_k": k80,
        "S_raw_right_G_wrong": b,
        "S_raw_wrong_G_right": c,
        "sign_test_p_S_raw_vs_G": sign_test_p(b, c),
        "S_cal_right_G_wrong": bc_,
        "S_cal_wrong_G_right": cc_,
        "sign_test_p_S_cal_vs_G": sign_test_p(bc_, cc_),
        "G_unparsed": sum(1 for x in g1 if x is None),
        "G_second_pass_changed": sum(1 for a, b2 in zip(g1, g2) if a != b2),
        "BC_bias_log_mean_p": bias,
        "meanlog_bias": ml_bias,
        "mass_median": med(masses),
        "mass_min": min(masses),
        "items_mass_below_0.95": sum(1 for m in masses if m < 0.95),
        "label_first_token_outside_top100": sum(1 for r in s for lp in r["lp"] if lp is None),
        "S_pred_counts_raw": [s_raw.count(k) for k in range(7)],
        "S_pred_counts_cal": [s_cal.count(k) for k in range(7)],
        "gold_counts": [gold.count(k) for k in range(7)],
    }
    out["kill_acc"] = (out["acc_G"] - out["acc_S_calibrated_BC"]) > 0.07 + 1e-9
    a = out["auroc_margin_raw_vs_S_raw_wrong"]
    out["kill_auroc"] = a is not None and a < 0.60
    out["KILL"] = bool(out["kill_acc"] or out["kill_auroc"])
    return out


def selftest():
    # AUROC against brute force, with ties
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(4, 40)
        sc = [rng.choice([0.0, 0.1, 0.2, 0.5, 0.9]) if rng.random() < 0.5 else rng.random() for _ in range(n)]
        y = [rng.random() < 0.4 for _ in range(n)]
        pos = [s for s, t in zip(sc, y) if t]
        neg = [s for s, t in zip(sc, y) if not t]
        got = auroc(sc, y)
        if not pos or not neg:
            assert got is None
            continue
        want = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg) / (len(pos) * len(neg))
        assert abs(got - want) < 1e-12, (got, want)
    # BC on a hand case: a class the model over-predicts is pulled back
    rows = [[0.7, 0.3], [0.6, 0.4], [0.8, 0.2], [0.55, 0.45]]
    cal, bias = bc_scores(rows)
    assert abs(bias[0] - math.log(0.6625)) < 1e-9 and abs(bias[1] - math.log(0.3375)) < 1e-9, bias
    assert [argmax(c) for c in cal] == [0, 1, 0, 1], cal  # the batch's own prior is divided out
    # margin, sign test, top80
    assert abs(margin([0.5, 0.3, 0.2]) - 0.2) < 1e-12
    assert sign_test_p(0, 0) == 1.0 and abs(sign_test_p(1, 1) - 1.0) < 1e-12 and sign_test_p(10, 0) < 0.003
    acc, k = top_conf_accuracy([0.9, 0.8, 0.7, 0.6, 0.1], [True, True, True, True, False])
    assert (acc, k) == (1.0, 4)
    # an item whose label first token fell out of the top 100 is -inf: its mass leaves the renormalisation
    p, m = renorm([math.log(0.5), None, math.log(0.25)])
    assert abs(p[0] - 2 / 3) < 1e-12 and p[1] == 0.0 and abs(m - 0.75) < 1e-12
    # the whole analysis on a synthetic run
    items = [{"gold": i % 7} for i in range(70)]
    s = []
    for it in items:
        lp = [math.log(0.02)] * 7
        lp[it["gold"]] = math.log(0.88)
        s.append({"lp": lp})
    g = [it["gold"] for it in items]
    r = analyse(items, g, s, g)
    assert r["acc_G"] == r["acc_S_raw"] == r["acc_S_calibrated_BC"] == 1.0 and not r["KILL"] and r["G_second_pass_changed"] == 0
    print("labelscore-probe selftest ok")


# ---------------------------------------------------------------------------------------------------------- server

class Server:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"

    def call(self, method, path, body=None, timeout=1800):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{method} {path}: HTTP {e.code}: {e.read()[:600]!r}")
        wall = (time.perf_counter() - t0) * 1000
        try:
            return json.loads(raw), wall
        except json.JSONDecodeError:
            return raw.decode(errors="replace"), wall

    def tokenize(self, text):
        d, _ = self.call("POST", "/tokenize", {"content": text, "add_special": False})
        return d["tokens"]


def build_messages(data, label_words, title):
    shots = "\n\n".join(f'헤드라인: {s["title"]}\n답: {{"label": "{label_words[s["gold"]]}"}}' for s in data["shots"])
    system = (
        "다음 뉴스 헤드라인의 주제를 분류하세요. 분류는 "
        + ", ".join(label_words)
        + ' 중 하나입니다. 답은 {"label": "<분류>"} 형식의 JSON 한 개로만 쓰세요.\n\n예시:\n\n'
        + shots
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": f"헤드라인: {title}"}]


def schema(label_words):
    return {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": list(label_words)}},
        "required": ["label"],
    }


def timings_of(d):
    t = d.get("timings") or {}
    return {k: t.get(k) for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")}


def run(args):
    data = json.load(open(args.data, encoding="utf-8"))
    srv = Server(args.port)
    os.makedirs(args.out, exist_ok=True)
    n = args.n or len(data["items"])
    items = data["items"][:n]
    log = open(os.path.join(args.out, "run.log"), "w", encoding="utf-8")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    props, _ = srv.call("GET", "/props")
    json.dump(props, open(os.path.join(args.out, "props.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    say(f"[run] model alias={props.get('model_alias') or props.get('model_path')!r} n_items={n} shots={len(data['shots'])}")

    # labels: first tokens must differ, else 1..7
    label_words = list(LABEL_NAMES)
    firsts = [srv.tokenize(w)[0] for w in label_words]
    say(f"[labels] words {label_words} first token ids {firsts}")
    if len(set(firsts)) != 7:
        label_words = [str(k + 1) for k in range(7)]
        firsts = [srv.tokenize(w)[0] for w in label_words]
        say(f"[labels] FIRST TOKENS COLLIDE: the labels are written 1..7 instead; first token ids {firsts}")
        assert len(set(firsts)) == 7
    labels_mode = "words" if label_words == LABEL_NAMES else "digits"
    opening_ids = srv.tokenize(OPENING)
    say(f"[opening] {OPENING!r} -> ids {opening_ids} pieces {[srv.call('POST', '/detokenize', {'tokens': [i]})[0]['content'] for i in opening_ids]}")

    def chat_body(title, extra=None):
        b = {
            "messages": build_messages(data, label_words, title),
            "temperature": 0,
            "max_tokens": 64,
            "chat_template_kwargs": THINK_OFF,
            "response_format": {"type": "json_schema", "json_schema": {"name": "label", "schema": schema(label_words)}},
        }
        if extra:
            b.update(extra)
        return b

    def apply(title):
        b = {"messages": build_messages(data, label_words, title), "chat_template_kwargs": THINK_OFF, "return_prompt_ids": True}
        d, _ = srv.call("POST", "/apply-template", b)
        return d

    at = apply(items[0]["title"])
    # thinking off = the template closes the think span itself: the prompt ends with an empty `<think>...</think>` (this template writes
    # `<think></think>`, others `<think>\n\n</think>\n\n`)
    tail = at["prompt"].rstrip()
    k = tail.rfind("<think>")
    if k < 0 or not tail.endswith("</think>") or tail[k + len("<think>"): -len("</think>")].strip():
        raise SystemExit(f"thinking is not off in the rendered prompt; its tail: {at['prompt'][-120:]!r}")
    say(f"[template] thinking off confirmed (enable_thinking=false); rendered tail {at['prompt'][-70:]!r}; prompt ids {len(at['prompt_ids'])}")
    sys_ids = len(srv.tokenize(build_messages(data, label_words, "x")[0]["content"]))
    say(f"[prefix] the system message alone is about {sys_ids} tokens")
    first_gen_example = chat_body(items[0]["title"])

    def arm_g(it, extra=None):
        d, wall = srv.call("POST", "/v1/chat/completions", chat_body(it["title"], extra))
        content = d["choices"][0]["message"].get("content")
        label = None
        try:
            lab = json.loads(content)["label"]
            if lab in label_words:
                label = label_words.index(lab)
        except (TypeError, ValueError, KeyError):
            pass
        return {"label": label, "content": content, "usage_prompt": (d.get("usage") or {}).get("prompt_tokens"),
                "t": timings_of(d), "wall_ms": wall, "finish": d["choices"][0].get("finish_reason"), "raw": d}

    s_example = {}

    def arm_s(it):
        ids = apply(it["title"])["prompt_ids"] + opening_ids
        body = {"prompt": ids, "n_predict": 1, "n_probs": TOP, "temperature": 0, "cache_prompt": True, "return_tokens": True}
        if not s_example:
            s_example["body"] = {**body, "prompt": f"<{len(ids)} token ids: the chat route's prompt_ids + the ids of {OPENING!r}>"}
        d, wall = srv.call("POST", "/completion", body)
        cp = d.get("completion_probabilities") or []
        if not cp:
            raise SystemExit(f"S: no completion_probabilities in {json.dumps(d, ensure_ascii=False)[:500]}")
        top = {e["id"]: e["logprob"] for e in cp[0]["top_logprobs"]}
        lp = [top.get(t) for t in firsts]
        return {"lp": lp, "tok": cp[0].get("token"), "argmax_all_id": cp[0].get("id"), "n_top": len(top),
                "prompt_tokens": d.get("tokens_evaluated"), "t": timings_of(d), "wall_ms": wall}

    # cross-check: how the schema path tokenises the opening (G with logprobs takes the step arm)
    xc = []
    for it in data["warm"]:
        d = arm_g(it, {"logprobs": True, "top_logprobs": 1})["raw"]
        ents = d["choices"][0]["logprobs"]["content"]
        xc.append([e.get("id") for e in ents])
    say(f"[crosscheck] G with logprobs, token ids per warm-up item: {xc}")
    same_open = all(ids[: len(opening_ids)] == opening_ids for ids in xc)
    say(f"[crosscheck] the schema path's first {len(opening_ids)} ids equal S's forced opening ids: {same_open}")
    xs = [x[len(opening_ids)] if len(x) > len(opening_ids) else None for x in xc]
    say(f"[crosscheck] the first label token G picked {xs}; all among the 7 label first tokens: {all(x in firsts for x in xs)}")

    for _ in range(2):
        for it in data["warm"]:
            arm_g(it)
    for it in data["warm"]:
        arm_s(it)
    say("[warm] 2 x 3 G requests and 3 S requests done (not counted)")

    rows = [{"i": k, "guid": it["guid"], "title": it["title"], "gold": it["gold"]} for k, it in enumerate(items)]
    t0 = time.time()
    g1 = []
    for k, it in enumerate(items):
        r = arm_g(it)
        r.pop("raw")
        g1.append(r)
    say(f"[pass G1] {n} requests in {time.time() - t0:.1f} s (client wall, includes python/HTTP)")
    t0 = time.time()
    sres = [arm_s(it) for it in items]
    say(f"[pass S ] {n} requests in {time.time() - t0:.1f} s (client wall; each also made one /apply-template call)")
    t0 = time.time()
    g2 = []
    for k, it in enumerate(items):
        r = arm_g(it)
        r.pop("raw")
        g2.append(r)
    say(f"[pass G2] {n} requests in {time.time() - t0:.1f} s")

    with open(os.path.join(args.out, "items.jsonl"), "w", encoding="utf-8") as f:
        for k, row in enumerate(rows):
            row = dict(row)
            row["G1"], row["S"], row["G2"] = g1[k], sres[k], g2[k]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics, _ = srv.call("GET", "/metrics")
    open(os.path.join(args.out, "metrics.txt"), "w").write(metrics if isinstance(metrics, str) else json.dumps(metrics))

    res = analyse(items, [r["label"] for r in g1], sres, [r["label"] for r in g2])
    res["labels_mode"] = labels_mode
    res["label_first_token_ids"] = firsts
    res["opening_ids"] = opening_ids
    res["schema_path_opening_equals_S_opening"] = same_open
    res["system_message_tokens_about"] = sys_ids
    side = {}
    for name, rs in (("G1", g1), ("S", sres), ("G2", g2)):
        ts = [r["t"] for r in rs]
        pm = [t["prompt_ms"] for t in ts]
        dm = [t["predicted_ms"] for t in ts]
        tot = [(a or 0) + (b or 0) for a, b in zip(pm, dm)]
        side[name] = {
            "cache_n_median": med([t["cache_n"] for t in ts]),
            "cache_n_min": min((t["cache_n"] or 0) for t in ts),
            "cache_n_max": max((t["cache_n"] or 0) for t in ts),
            "prompt_n_median": med([t["prompt_n"] for t in ts]),
            "prompt_n_max": max((t["prompt_n"] or 0) for t in ts),
            "predicted_n_median": med([t["predicted_n"] for t in ts]),
            "prompt_ms_median": med(pm),
            "predicted_ms_median": med(dm),
            "prompt_plus_predicted_ms_median": med(tot),
            "prompt_plus_predicted_ms_p10_p90": [sorted(tot)[len(tot) // 10], sorted(tot)[(len(tot) * 9) // 10]],
            "client_wall_ms_median": med([r["wall_ms"] for r in rs]),
        }
    res["side_readings_no_lease"] = side
    res["G_usage_prompt_tokens_median"] = med([r["usage_prompt"] for r in g1])
    res["S_prompt_tokens_median"] = med([r["prompt_tokens"] for r in sres])
    res["example_G_request"] = {k: (v if k != "messages" else
                                    [{"role": "system", "content": first_gen_example["messages"][0]["content"][:240] + " ... (35 shots)"},
                                     first_gen_example["messages"][1]])
                                for k, v in first_gen_example.items()}
    res["example_S_request"] = s_example["body"]
    json.dump(res, open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(res, say)


def report(res, say):
    f = lambda x: "n/a" if x is None else f"{x:.3f}"
    say("\n===== c1probe result =====")
    n = res["n"]
    say(f"n = {n}; labels written as {res['labels_mode']}; gold counts {res['gold_counts']}")
    say(f"accuracy G (generate, greedy, schema)        {f(res['acc_G'])}   wrong {res['n_G_wrong']}  unparsed {res['G_unparsed']}")
    say(f"accuracy S raw (argmax of the 7)             {f(res['acc_S_raw'])}   wrong {res['n_S_raw_wrong']}")
    say(f"accuracy S calibrated (BC: log p - log mean p) {f(res['acc_S_calibrated_BC'])}   wrong {res['n_S_cal_wrong']}")
    say(f"accuracy S calibrated (mean of log p variant)  {f(res['acc_S_calibrated_meanlog'])}")
    say(f"agreement G vs S raw / vs S cal              {f(res['agree_G_vs_S_raw'])} / {f(res['agree_G_vs_S_cal'])}")
    say(f"paired S raw vs G: S right G wrong {res['S_raw_right_G_wrong']}, S wrong G right {res['S_raw_wrong_G_right']}, sign-test p {f(res['sign_test_p_S_raw_vs_G'])}")
    say(f"paired S cal vs G: S right G wrong {res['S_cal_right_G_wrong']}, S wrong G right {res['S_cal_wrong_G_right']}, sign-test p {f(res['sign_test_p_S_cal_vs_G'])}")
    say(f"AUROC of S raw margin for 'S raw is wrong'   {f(res['auroc_margin_raw_vs_S_raw_wrong'])}   (cal margin vs cal wrong: {f(res['auroc_margin_cal_vs_S_cal_wrong'])})")
    say(f"accuracy on the {res['top80_k']} most confident (S raw / by raw margin)  {f(res['acc_top80_S_raw_by_raw_margin'])}   (S cal / by cal margin: {f(res['acc_top80_S_cal_by_cal_margin'])})")
    say(f"S probability mass on the 7 labels: median {f(res['mass_median'])}, min {f(res['mass_min'])}, items below 0.95: {res['items_mass_below_0.95']}; label first tokens outside the top 100: {res['label_first_token_outside_top100']}")
    say(f"S predictions raw {res['S_pred_counts_raw']} cal {res['S_pred_counts_cal']}  (gold {res['gold_counts']})")
    say(f"second G pass: answers changed {res['G_second_pass_changed']} of {n}; accuracy {f(res['acc_G_second_pass'])}")
    say(f"schema path's opening ids equal S's opening ids: {res['schema_path_opening_equals_S_opening']}")
    say("side readings [side reading, no lease] (server `timings`, ms):")
    for name, s in res["side_readings_no_lease"].items():
        say(f"  {name}: cache_n median {s['cache_n_median']} (min {s['cache_n_min']}, max {s['cache_n_max']}), prompt_n median {s['prompt_n_median']} (max {s['prompt_n_max']}), "
            f"predicted_n median {s['predicted_n_median']}, prompt_ms {f(s['prompt_ms_median'])} + predicted_ms {f(s['predicted_ms_median'])}, "
            f"median of the sum {f(s['prompt_plus_predicted_ms_median'])} (p10..p90 {s['prompt_plus_predicted_ms_p10_p90'][0]:.1f}..{s['prompt_plus_predicted_ms_p10_p90'][1]:.1f}); "
            f"client wall median {f(s['client_wall_ms_median'])}")
    say(f"kill rule: accuracy {'TRIPPED' if res['kill_acc'] else 'not tripped'} (G - S_cal = {res['acc_G'] - res['acc_S_calibrated_BC']:+.3f}, bar > 0.07); "
        f"AUROC {'TRIPPED' if res['kill_auroc'] else 'not tripped'} (bar < 0.60)  => {'KILL' if res['KILL'] else 'NOT KILLED'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=0)
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"prepare": lambda: prepare(a.out), "run": lambda: run(a), "selftest": selftest}[a.mode]()


if __name__ == "__main__":
    main()
