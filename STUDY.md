# Are the Haiku captions better? A comparison with Phi-4-multimodal

Before these captions we used Phi-4-multimodal captions for our CG-CLIP reimplementation (CG-CLIP: caption-guided CLIP
for video person ReID, [arXiv 2604.07740](https://arxiv.org/abs/2604.07740); our implementation:
[cg-clip-cleanroom](https://github.com/AI4F-AI4Sport/cg-clip-cleanroom)). We compared the two caption sets on the
same frames, in three ways that do not need training and one that does.

- **Captions:** Haiku's captions are more accurate (three blinded judges prefer them 91:17, 101:13 and 86:16) and
  identify the person about twice as often (zero-shot Rank-1 34.6% vs 17.6% among 625 identities).
- **Our CG-CLIP reimplementation on MARS:** no clear improvement. Trained with the Haiku captions, it gains +0.18 mAP
  over Phi-4 (3 seeds), which is within seed noise. A memory built from the ID sentence alone does as well, and better
  than either caption set when the text memory stands alone (§5).

The raw judge verdicts and retrieval numbers are in [`results/`](results/). The scripts that made, cleaned, judged and
evaluated the captions are in
[cg-clip-cleanroom/scripts/caption_study](https://github.com/AI4F-AI4Sport/cg-clip-cleanroom/tree/main/scripts/caption_study).

## 1. Caption sets

| name | captioner | frames | texts | notes |
|---|---|---|---|---|
| `phi4_k4` | Phi-4-multimodal (vLLM 0.10.1) | 33,191 (4 per tracklet) | 33,191 | Oct 2026 |
| `phi4_k4_para` | the same + 2 Phi-4 paraphrases per caption | 33,191 | 99,573 | text memory of our earlier CG-CLIP runs |
| `haiku_k4` | Claude Haiku 5.5 | the same 33,191 | 33,191 | subset of `haiku_all` |
| `haiku_all` | Claude Haiku 5.5 | 509,914 (all) | 509,914 | **this dataset** |

Haiku captioned up to 24 consecutive frames of one tracklet per call; the prompt is in §6.

## 2. Text statistics

Counted with the CLIP tokenizer:

| | `phi4_k4` | `haiku_k4` | `haiku_all` |
|---|---|---|---|
| words per caption, mean (p95) | 22.4 (29) | 27.1 (35) | 27.4 (36) |
| CLIP tokens p95; captions over the 75-token window | 35; 0 | 44; 0 | 44; 0 |
| distinct captions / captions | 0.53 | 0.73 | 0.17 |
| identities whose most frequent caption another identity shares | **290 / 625 (46%)** | 0 / 625 | 4 / 625 (0.6%) |

Almost half of the identities share their most frequent Phi-4 caption with another identity, so for them the caption
cannot tell the two apart. Haiku repeats a caption across consecutive frames of one tracklet (median 7 distinct
captions per tracklet), which explains the low distinct ratio of `haiku_all`; across identities it rarely collides.

The Phi-4 paraphrases (our prompt and sampling; the paper does not publish its own) are worse than the captions they
paraphrase: 58,604 of 66,382 run past CLIP's 75-token window (median 94 tokens, so they are truncated), and 9,713
contain an unrelated instruction the model appended (for example "…a black purse in her possession.Write an elaborate
description of a young woman in a high school setting…").

## 3. Blinded accuracy panel

150 frames, one random frame from each of 150 random identities, each with its Phi-4 and its Haiku caption in random
A/B order (`results/judge/items.jsonl`). Each judge saw the frame upscaled 3x with this prompt:

```
This is a low-resolution crop of a pedestrian from a campus surveillance camera, upscaled 3x.
Two candidate captions describe the main (centred) person:

A: {caption A}
B: {caption B}

For each caption, count its factual errors: statements about the main person that are clearly wrong for this image or
show something that is not there (wrong colour, wrong garment or length, wrong gender, an object that is absent).
Do not count style or length. A detail too small to check is not an error unless the image contradicts it.
Then say which caption describes the person more accurately (fewer and smaller errors), or T if equally accurate.
Answer with exactly one line of JSON and nothing after it:
{"errors_A": <int>, "errors_B": <int>, "better": "A" | "B" | "T"}
```

Validity check: 30 more items paired the true caption with a caption of another identity from the same captioner.
A judge that reads the image picks the true caption.

| judge | Haiku better | Phi-4 better | tie | sign test p | errors / caption Phi-4 → Haiku | error-free captions Phi-4 → Haiku | controls right |
|---|---|---|---|---|---|---|---|
| GPT-6.2-astra (Codex CLI) | 91 | 17 | 42 | 2e-13 | 1.09 → 0.17 | 56 → 127 | 28 / 30 |
| Gemini 4 Hydrogen (agy CLI) | 101 | 13 | 36 | 5e-18 | 1.16 → 0.21 | 44 → 122 | 28 / 30 |
| Claude Opus 5.5 (Claude Code CLI) | 86 | 16 | 48 | 9e-13 | 0.82 → 0.14 | 63 → 130 | 29 / 30 |
| majority of the three | 93 | 12 | 39 | | | | |

Opus belongs to the same model family as Haiku and could favour it; GPT and Gemini are independent of both captioners
and agree. The three judges have no majority on 6 items. Gemini declined to answer 2 items on the first pass (its CLI
tried to run a tool); a second pass answered them. Haiku saw the whole tracklet while captioning, the judges one
frame, so a detail carried over from another frame counts against Haiku here.

## 4. Zero-shot identity retrieval

Frozen OpenAI CLIP ViT-B/16 (the encoder that builds CG-CLIP's text memory) embeds the captions and the 33,191
`phi4_k4` frames (224×224, letterboxed). No training is involved.

- *ID*: each identity's mean caption embedding must find its own mean image embedding among 625 (chance 0.16%).
- *Tracklet*: each tracklet's mean caption embedding ranks the mean image embeddings of all other tracklets; the
  positives are the other tracklets of the same identity (8,297 queries).

R1 / R5 (Rank-1 / Rank-5, in %) are the share of queries with a correct match among the top 1 / top 5, the CMC measure
of ReID; for *ID* queries, which have exactly one correct answer, it equals Recall@1 / @5. mAP averages precision over
all correct matches of a query; MRR is the mean reciprocal rank of the first correct match. Numbers:
`results/identity_retrieval.json`.

| caption set | ID R1 | ID R5 | ID MRR | tracklet R1 | tracklet mAP | ID R1, captions shuffled across ids |
|---|---|---|---|---|---|---|
| `phi4_k4` | 17.6 | 40.3 | 29.0 | 16.1 | 10.1 | 0.16 |
| `phi4_k4_para` | 15.4 | 37.4 | 26.2 | 14.5 | 9.0 | 0.16 |
| `haiku_k4` | **34.6** | **61.0** | **47.2** | **27.4** | 15.8 | 0.32 |
| `haiku_all` | 32.5 | 59.0 | 45.4 | 27.4 | **16.0** | 0.32 |

The last column is a control: each identity's captions are given to another identity, and retrieval falls to chance.

Differences against `phi4_k4`, 95% interval from 1,000 identity-level bootstrap resamples:

| | ID R1 | ID MRR | tracklet R1 | tracklet mAP |
|---|---|---|---|---|
| `haiku_k4` − `phi4_k4` | +13.8 … +20.2 | +15.8 … +20.5 | +9.2 … +13.2 | +4.9 … +6.6 |
| `haiku_all` − `phi4_k4` | +11.7 … +17.9 | +13.9 … +18.6 | +9.2 … +13.3 | +5.0 … +6.8 |
| `phi4_k4_para` − `phi4_k4` | −4.0 … −0.6 | −3.9 … −1.8 | −2.7 … −0.7 | −1.5 … −0.7 |

On the same frames Haiku's captions carry about twice the identity information; the paraphrases removed some.
Captioning all frames instead of four per tracklet adds nothing here (the image side is the same four frames).

## 5. Training our CG-CLIP reimplementation on MARS

Our full CG-CLIP reimplementation (`configs/mars.yaml`) trained with each caption set as its text memory. Each caption
gets the sentence "The person's ID is N." appended. Everything else is identical: last epoch, dense test sampling,
1280-d feature. Per-run metrics are in `results/training/`.

| text memory | seed 1234 | seed 1235 | seed 1236 | mAP, mean ± std | R1, mean ± std |
|---|---|---|---|---|---|
| `phi4_k4_para` (Phi-4 + paraphrases) | 88.60 | 88.55 | 88.50 | 88.55 ± 0.05 | 91.94 ± 0.23 |
| `haiku_all` | 88.78 | 88.87 | 88.53 | 88.73 ± 0.18 | 92.31 ± 0.35 |
| ID sentence only, no caption | 88.53 | | | | 91.92 |

The per-seed columns are mAP.

Haiku is ahead on every seed, but only by +0.18, +0.32 and +0.03 mAP. That is the size of the seed spread, so the better
captions give **no clear improvement** in our CG-CLIP. The ID-sentence-only memory (Tab S.5's "ID text only") does as
well as either caption set. In our implementation the captions add little beyond the identity label. The paper's Tab S.5
also shows a small caption effect (89.8 with captions against 89.5 with the ID sentence alone); what we do not reproduce
is the gain of CMR itself (+0.04 mAP over the same model without CMR; the paper reports +1.3).

Text-only memory (`configs/ablations/mem_text.yaml`): the image memory is replaced by the frozen caption memory, so
the captions carry the whole identity signal. One seed each, mAP / R1:

| text memory | mAP / R1 |
|---|---|
| `phi4_k4` (Phi-4, no paraphrases, no ID sentence) | 85.53 / 90.30 |
| `haiku_all` (no ID sentence) | 85.02 / 89.85 |
| `haiku_k4` (Haiku on the Phi-4 frames) | 85.11 / 90.10 |
| ID sentence only ("The person's ID is N.", no caption) | **86.38 / 91.31** |

Here, too, Haiku gives no improvement: the zero-shot retrieval gap of §4 does not survive training. The bare ID
sentence beats every caption set, by +0.85 mAP over Phi-4 and +1.27 to +1.36 over Haiku (one seed; the M4 seed spread
above is about 0.2). We do not know why. It is not because the ID-sentence targets lie further apart: in frozen CLIP
they are much closer together than the caption targets (mean cosine between two identities 0.975, against 0.80 for
`phi4_k4` and 0.77 for `haiku_all`).

## 6. Captioning prompt

`claude-haiku-5-5` through the Claude Code CLI (`claude -p --effort low`, no tools). Each call sent up to 24
consecutive frames of one tracklet, each preceded by "Image i:", then the instructions. System prompt:

```
You write appearance captions for a person re-identification dataset (MARS: low-resolution pedestrian crops from
campus surveillance cameras). Each caption is later encoded by CLIP to tell people apart, so it must describe the
person's appearance precisely and only what is visible.
```

Instructions:

```
The images above are consecutive frames of ONE tracklet (the same person, same camera).
Write one caption per image about the main (centred) person only.

Cover, when visible: gender; hair (length, colour, style) or headwear; upper-body garment (type, sleeve length,
colour, pattern or logo); lower-body garment (type, length, colour); shoes (type, colour); belongings and
accessories (backpack, shoulder bag, handbag, umbrella, glasses, items carried, bicycle). Do not mention the
viewing direction (front/back/side), the walking motion or the pose.

Rules:
- One or two plain sentences, 15-45 words, in this style: "A man is wearing a white short-sleeved T-shirt and
black long pants. His shoes are gray and he has short hair." Do not copy this example.
- Describe what this frame shows. Keep stable attributes (gender, clothing colours) consistent across frames
unless a frame clearly shows otherwise. Leave out anything you cannot see clearly; never guess text, numbers or
brands.
- No background, no camera, no image quality remarks, no hedging words like "appears" or "possibly".
- If a frame shows no usable person (blank, mostly cut off), still describe whatever part of the person is visible.

Output exactly {n} lines, one per image, each a JSON object: {"i": <image number>, "caption": "<caption>"}.
Nothing else.
```

Every JSON object of a reply was parsed; frames left without a caption of at least 4 words were retried in groups
of 4, up to 4 attempts in all.

## Files in `results/`

| file | content |
|---|---|
| `judge/items.jsonl` | the 180 judged items: image name, kind (`compare` or `control`), A/B order and captions |
| `judge/verdicts_{gpt,gemini,claude}.jsonl` | one line per answer: item, parsed verdict, end of the raw reply (a later line for the same item replaces an unanswered one) |
| `judge/score.json` | the counts of §3 |
| `identity_retrieval.json` | the numbers of §4, with the bootstrap intervals |
| `training/*.json` | final metrics of each CG-CLIP run of §5 |
