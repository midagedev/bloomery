#!/usr/bin/env python3
"""The goldens of the mistral5 tokenizer and chat renderer: the ids mistral-common gives the inputs
in tests/fixtures/mistral5/requests.json, on a tekken.json.

Run it pinned (the version the reference vLLM requires is >= 2.0.0rc1):

    uv run --no-project --prerelease allow --with 'mistral-common[image]==2.0.0rc1' \
        python -I crates/tokenizer/tools/mistral5-oracle.py ids   <tekken.json> <out.json>
    uv run ... python -I crates/tokenizer/tools/mistral5-oracle.py fixture <real tekken.json> <fixture.json>

`ids` writes, for a tekken.json: the ids of every text (`Tekkenizer.encode`, no BOS or EOS), of
the text of all the special tokens joined by spaces, of every chat (`ChatCompletionRequest.from_openai`
then `encode_chat_completion`, so the image placeholder is already expanded), and the token grid
of each image size.

`diff` writes a larger corpus of ids for the `hw_` differential test (`diff <tekken.json> <out.tsv> [tree]`).

`fixture` cuts the real file to the tokens the inputs use and their parts (the byte tokens, then
every token an input encodes to, then every token that is a part of one of those, recursively),
ranks renumbered in order, all 1000 special tokens kept: a file mistral-common loads like the real
one, small enough to check in, on which the engine's ids are compared at every test run.
"""
import base64, hashlib, json, os, sys
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
REQUESTS = os.path.join(HERE, '..', 'tests', 'fixtures', 'mistral5', 'requests.json')

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def requests():
    return json.load(open(REQUESTS))


def chat_ids(tok, chat):
    r = chat['request']
    kw = {k: r[k] for k in ('reasoning_effort', 'response_format') if k in r}
    req = ChatCompletionRequest.from_openai(messages=r['messages'], tools=r.get('tools'), **kw)
    return tok.encode_chat_completion(req).tokens


def grids(tok, sizes):
    enc = tok.instruct_tokenizer.image_encoder
    class Stub:  # `_image_to_num_tokens` reads the size alone
        def __init__(self, w, h): self.size = (w, h)
    return {f'{w}x{h}': list(enc._image_to_num_tokens(Stub(w, h))) for w, h in sizes}


def ids(path, out):
    req = requests()
    raw = open(path, 'rb').read()
    tok = MistralTokenizer.from_file(path)
    tk = tok.instruct_tokenizer.tokenizer
    assert isinstance(tk, Tekkenizer)
    specials = [s['token_str'] for s in json.loads(raw)['special_tokens']]
    doc = {
        'source': {
            'mistral_common': version('mistral-common'),
            'tekken_sha256': hashlib.sha256(raw).hexdigest(),
            'tekken_version': json.loads(raw)['config']['version'],
            'n_vocab': tk.n_words,
        },
        'texts': {t['name']: tk.encode(t['text'], bos=False, eos=False) for t in req['texts']},
        'specials_joined': tk.encode(' '.join(specials), bos=False, eos=False),
        'chats': {c['name']: chat_ids(tok, c) for c in req['chats']},
        'image_grids': grids(tok, req['image_sizes']),
    }
    with open(out, 'w') as f:
        json.dump(doc, f, ensure_ascii=False, separators=(',', ':'))
    print(out, os.path.getsize(out), 'bytes;', len(doc['texts']), 'texts,', len(doc['chats']), 'chats')


def fixture(path, out):
    req = requests()
    d = json.load(open(path))
    tok = MistralTokenizer.from_file(path)
    tk = tok.instruct_tokenizer.tokenizer
    n_special = d['config']['default_num_special_tokens']
    vocab = d['vocab']
    raw_of = [base64.b64decode(e['token_bytes']) for e in vocab]
    rank_of = {b: i for i, b in enumerate(raw_of)}
    used = set(range(256))
    for t in req['texts']:
        used.update(i - n_special for i in tk.encode(t['text'], bos=False, eos=False))
    used.update(i - n_special for i in tk.encode(' '.join(s['token_str'] for s in d['special_tokens']), bos=False, eos=False))
    for c in req['chats']:
        used.update(i - n_special for i in chat_ids(tok, c) if i >= n_special)
    stack = list(used)
    while stack:
        r = stack.pop()
        b = raw_of[r]
        for cut in range(1, len(b)):
            for part in (b[:cut], b[cut:]):
                p = rank_of.get(part)
                if p is not None and p not in used:
                    used.add(p); stack.append(p)
    keep = sorted(used)
    new_vocab = [{'rank': i, 'token_bytes': vocab[r]['token_bytes'], 'token_str': vocab[r]['token_str']} for i, r in enumerate(keep)]
    cfg = dict(d['config'])
    cfg['default_vocab_size'] = cfg['num_vocab_tokens'] = len(new_vocab) + n_special
    doc = {'config': cfg, 'vocab': new_vocab, 'special_tokens': d['special_tokens'], 'image': d['image'], 'model_settings_builder': d['model_settings_builder']}
    with open(out, 'w') as f:
        json.dump(doc, f, ensure_ascii=False, separators=(',', ':'))
    print(out, os.path.getsize(out), 'bytes;', len(new_vocab), 'vocab tokens kept of', len(vocab))


def diff(path, out, tree=None):
    """A differential corpus for the `hw_` test: one row `<text hex>\t<ids>` each for every vocabulary
    token that is UTF-8 text, 100 000 concatenations of two to four such tokens (seed 3), runs of
    one character (a few hundred characters, lengths 1 to 40 and a few longer), and each `.md` and
    `.rs` file under `tree`; a `# complete\t<rows>` trailer last."""
    import random
    raw = json.load(open(path))
    tk = MistralTokenizer.from_file(path).instruct_tokenizer.tokenizer
    texts = []
    for e in raw['vocab']:
        try:
            texts.append(base64.b64decode(e['token_bytes']).decode('utf-8'))
        except UnicodeDecodeError:
            pass
    pool = list(texts)
    rng = random.Random(3)
    for _ in range(100000):
        texts.append(''.join(rng.choice(pool) for _ in range(rng.randint(2, 4))))
    chars = [chr(c) for c in list(range(0x20, 0x7f)) + [0x0a, 0x0d, 0x09, 0xa0, 0xe9, 0xc9, 0x3b1, 0x413, 0x4e2d, 0xac00, 0x1f600, 0x301, 0x663]]
    for ch in chars:
        for n in list(range(1, 41)) + [64, 100, 257, 1000]:
            texts.append(ch * n)
    if tree:
        for root, dirs, files in os.walk(tree):
            dirs[:] = sorted(d for d in dirs if d not in ('target', '.git', 'node_modules'))
            for f in sorted(files):
                if f.endswith(('.md', '.rs')):
                    try:
                        texts.append(open(os.path.join(root, f), encoding='utf-8').read())
                    except (UnicodeDecodeError, OSError):
                        pass
    with open(out, 'w') as f:
        for t in texts:
            f.write(t.encode('utf-8').hex() + '\t' + ' '.join(map(str, tk.encode(t, bos=False, eos=False))) + '\n')
        f.write(f'# complete\t{len(texts)}\n')
    print(out, len(texts), 'rows')


if __name__ == '__main__':
    mode, args = sys.argv[1], sys.argv[2:]
    {'ids': ids, 'fixture': fixture, 'diff': diff}[mode](*args)
