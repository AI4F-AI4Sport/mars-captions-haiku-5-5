# MARS captions by Claude Haiku 5.5

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-AI4Sport%2Fmars--captions--haiku--5--5-yellow)](https://huggingface.co/datasets/AI4Sport/mars-captions-haiku-5-5)
[![GitHub](https://img.shields.io/badge/GitHub-study%20%26%20results-black)](https://github.com/AI4F-AI4Sport/mars-captions-haiku-5-5)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

An appearance caption for every image of the [MARS](https://zheng-lab-anu.github.io/Project/project_mars.html) video
person re-identification train split, written by Claude Haiku 5.5. That is 509,914 captions, covering 8,298 tracklets
of 625 identities.

```
bbox_train/0155/0155C2T0009F008.jpg
A man is wearing a blue short-sleeved polo shirt and black shorts. He has short dark hair and brown sandals.
```

The dataset contains no images. Each row points to a MARS image by its path relative to the MARS root, so you need
MARS itself from its authors.

## Load

```python
from datasets import load_dataset
captions = load_dataset("AI4Sport/mars-captions-haiku-5-5", split="train")

import pandas as pd                      # or the file directly
captions = pd.read_parquet("captions.parquet")
```

| field | example |
|---|---|
| `image` | `bbox_train/0001/0001C1T0001F001.jpg` |
| `pid` | `0001` |
| `camera` | `1` (1–6) |
| `tracklet` | `0001C1T0001` |
| `frame` | `1` |
| `caption` | 1–2 sentences, 27 words on average |

## How good are they

Caption-guided ReID models such as [CG-CLIP](https://arxiv.org/abs/2604.07740) build their text side from captions by
an open multimodal model. We compared Haiku with Phi-4-multimodal, the captioner of our
[CG-CLIP reimplementation](https://github.com/AI4F-AI4Sport/cg-clip-cleanroom), on the same 33,191 frames:

| | Phi-4-multimodal | Haiku 5.5 |
|---|---|---|
| more accurate, by blinded judges GPT-6.2-astra / Gemini 4 Hydrogen / Claude Opus 5.5 (150 frames) | 17 / 13 / 16 | **91 / 101 / 86** |
| factual errors per caption, by the same judges | 1.09 / 1.16 / 0.82 | **0.17 / 0.21 / 0.14** |
| identities whose usual caption also describes another identity | 290 of 625 | **0 of 625** |
| caption → identity retrieval with frozen CLIP, Rank-1 % (625 identities) | 17.6 | **34.6** |

The Phi-4 captions are our own (the paper's sample prompt, 4 frames per tracklet). The CG-CLIP authors' captions are
not public and may differ.

Better captions did not improve our CG-CLIP reimplementation, though. Trained on MARS with each caption set, it
scores 88.55 ± 0.05 mAP with Phi-4 and 88.73 ± 0.18 with Haiku (3 seeds). The difference is within seed noise, and a
text memory that holds only the sentence "The person's ID is N." does as well (88.53). Our reimplementation does not
reproduce the paper's gain from caption guidance on MARS, so this result is about our implementation, not about
CG-CLIP itself.

Method, prompts, confidence intervals and the CG-CLIP training runs are in
[STUDY.md](https://github.com/AI4F-AI4Sport/mars-captions-haiku-5-5/blob/main/STUDY.md). The raw judge verdicts are
in `results/`. Both are on GitHub only.

## How they were made

Claude Haiku 5.5 (`claude-haiku-5-5`) ran through the Claude Code CLI in October 2026. The run took 3 hours and cost
about $33 at list price. Each call captioned up to 24 consecutive frames of one tracklet, so attributes such as gender
and clothing colours stay consistent within a tracklet.

A caption covers:
- gender
- hair or headwear
- upper and lower garments
- shoes
- belongings

It leaves out pose, viewing direction and background.

In a spot check, 45 of 56 random frames were captioned correctly and 11 had a minor error; none had a major one.

## Limitations

- **Repeats.** Consecutive frames often share a caption: there are 86,832 distinct captions in all.
- **Carry-over.** A caption can mention a detail that is visible in another frame of the tracklet but not in its own.
- **Guesses.** Gender and age words ("woman", "boy", "girl") are the model's visual guess. On 256×128 crops, small
  details such as shoe type or logos are less reliable than garment colours.

## Use and license

The captions are under CC BY 4.0, commercial use included. They describe real people in a public research dataset:
please do not use them to identify, track or profile individuals. The MARS images are not included; get them from
the MARS authors. If you use the captions, please cite MARS:

```bibtex
@inproceedings{zheng2016mars,
  title     = {MARS: A Video Benchmark for Large-Scale Person Re-identification},
  author    = {Zheng, Liang and Bie, Zhi and Sun, Yifan and Wang, Jingdong and Su, Chi and Wang, Shengjin and Tian, Qi},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2016}
}
```
