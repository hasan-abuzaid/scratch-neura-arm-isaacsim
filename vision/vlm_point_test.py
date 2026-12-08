#!/usr/bin/env python3
"""Test MolmoPoint-8B on ONE photo: ask it a question, draw the points it gives back.

Run in the (vlm-env) terminal (NOT the ROS terminal):
    source ~/vlm-env/bin/activate
    python vlm_point_test.py ~/cubes_test.png "Point to all cubes."

Output:
    - terminal: the model's raw answer + every point as pixel (x, y)
    - ~/cubes_test_points.png: your photo with a red dot + number on every point

First start takes ~1-2 minutes (loading 35 GB from disk and shrinking it to fit GPU 0).
"""
import sys
import time

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

import os

MODEL = "/home/robotik-ag/models/MolmoPoint-8B"   # where you downloaded it
GPU = "cuda:0"                                     # the questions go in here
# The model (~18 GB at half size) does NOT fit on GPU 0 alone (tested 8 Dec: out of memory at
# part 7 of 8). 15 + 5 GB was also too little: pieces that fit nowhere were skipped ("meta tensor"
# error). So: up to 16 GB on GPU 0, up to 10 GB on GPU 1 (it uses only what it needs, ~2-4 GB).
MAX_MEMORY = {0: "16GiB", 1: "10GiB"}

photo = sys.argv[1] if len(sys.argv) > 1 else "/home/robotik-ag/cubes_test.png"
question = sys.argv[2] if len(sys.argv) > 2 else "Point to all cubes."
if not os.path.exists(photo):
    sys.exit(f"photo not found: {photo}   (find it with: find ~ -name 'cubes_test*')")

# 1. Load the model. bfloat16 = "shrink to half" (35 GB file -> ~18 GB in GPU memory)
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto", max_memory=MAX_MEMORY)
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, padding_side="left")
placed = set(str(d) for d in model.hf_device_map.values())
print(f"model pieces placed on: {sorted(placed)}")
if placed - {"0", "1", "cuda:0", "cuda:1"}:
    sys.exit("some model pieces are NOT on a GPU (cpu/disk/meta) -> raise MAX_MEMORY at the top")
print(f"model loaded in {time.time() - t:.0f} s, GPU memory used: GPU 0 {torch.cuda.memory_allocated(0) / 1e9:.1f} GB,"
      f" GPU 1 {torch.cuda.memory_allocated(1) / 1e9:.1f} GB")

# 2. The question + the photo, in the chat format the model expects
image = Image.open(photo).convert("RGB")
messages = [{"role": "user", "content": [{"type": "text", "text": question},
                                         {"type": "image", "image": image}]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    return_dict=True, padding=True, return_pointing_metadata=True)
metadata = inputs.pop("metadata")            # needed later to turn the answer into pixels
inputs = {k: v.to(GPU) for k, v in inputs.items()}

# 3. Let the model answer
t = time.time()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    output = model.generate(**inputs, logits_processor=model.build_logit_processor_from_inputs(inputs),
                            max_new_tokens=200)
answer = processor.post_process_image_text_to_text(
    output[:, inputs["input_ids"].size(1):], skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
print(f"answer in {time.time() - t:.1f} s:\n  {answer}")

# 4. Turn the answer into pixel points: each is [object_id, image_number, x, y]
points = model.extract_image_points(answer, metadata["token_pooling"], metadata["subpatch_mapping"],
                                    metadata["image_sizes"])
print(f"{len(points)} point(s):")
for obj_id, img_no, x, y in points:
    print(f"  #{obj_id}  x={float(x):.0f}  y={float(y):.0f}  (pixels)")

# 5. Draw them on the photo and save
draw = ImageDraw.Draw(image)
for obj_id, img_no, x, y in points:
    x, y = float(x), float(y)
    draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=(255, 0, 0), width=3)
    draw.text((x + 10, y - 10), f"#{obj_id}", fill=(255, 0, 0))
out = photo.rsplit(".", 1)[0] + "_points.png"
image.save(out)
print(f"saved {out}")
