#!/usr/bin/env python3
"""The image prompts of a vision dump against mistral-common's own chat encoding.

    vision_prompt_check.py <prompts.json> <tekken.json> NAME=PATH [NAME=PATH ...] [--question TEXT]

`<prompts.json>` is the `<dump dir>.prompts.json` of `vision_taps.py dump` (`{name: {"ids": [...]}}`). Each image is encoded as one user
turn through `MistralTokenizer.encode_chat_completion`, with the image before the question and after it (the template puts the image
first either way), header included, and the whole id list must equal the dump's. Exit 0 when every one does, 1 otherwise.

This is the check that would have caught the fixture-vocabulary header the first dump carried (2026-12-18): the dump's prompt was
assembled by hand, and the gate's template render agreed with it only after both were fixed; mistral-common is the third, independent
path. OpenCV lives beside the oracle venv (`VISION_PYLIB`, default /root/chonk/vision/pylib), as in `vision_taps.py`.
"""
import argparse
import json
import os
import sys

try:
    import cv2  # noqa: F401
except ImportError:
    sys.path.append(os.environ.get("VISION_PYLIB", "/root/chonk/vision/pylib"))
    import cv2  # noqa: F401

from mistral_common.protocol.instruct.messages import ImageChunk, TextChunk, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("tekken")
    ap.add_argument("image", nargs="+", help="NAME=PATH")
    ap.add_argument("--question", default="Describe this image.")
    a = ap.parse_args()
    mt = MistralTokenizer.from_file(a.tekken)
    want = json.load(open(a.prompts))
    bad = 0
    for spec in a.image:
        name, path = spec.split("=", 1)
        img = Image.open(path)
        for order in ("image_first", "text_first"):
            image, text = ImageChunk(image=img), TextChunk(text=a.question)
            content = [image, text] if order == "image_first" else [text, image]
            got = mt.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=content)])).tokens
            ok = got == want[name]["ids"]
            bad += not ok
            print(f"{name} {order}: {len(got)} ids against the dump's {len(want[name]['ids'])}: {'equal' if ok else 'DIFFERENT'}")
    print("vision_prompt_check:", "PASS" if bad == 0 else f"FAIL ({bad} differ)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
