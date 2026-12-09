# Literature Review — Highway Vehicle Intelligence Pipeline

*Compiled 2026-12-09 from web searches. Scope: worldwide state of the art, with Pakistan as the target deployment setting.*

> **Status of verification.** Every paper below was found in a search result with a working link. Most were checked only at the abstract or snippet level. Before citing any number in a paper or CV, open the PDF and confirm it. Items marked ⚠️ are self-reported (GitHub repos) or only partially checked.

---

## 1. License Plate Recognition (ALPR)

### 1.1 Worldwide state of the art

| Work | Venue / year | What it does | Limitation relevant to us |
|---|---|---|---|
| Laroca et al., *A Robust Real-Time ALPR Based on the YOLO Detector* — [arXiv 1802.09567](https://arxiv.org/pdf/1802.09567) | IJCNN 2018 | YOLO-based layout-independent ALPR; introduced UFPR-ALPR (Brazil) | Latin characters only |
| Laroca et al., *On the Cross-dataset Generalization in License Plate Recognition* — [arXiv 2201.00267](https://arxiv.org/abs/2201.00267) | VISAPP 2022 | 12 OCR models × 9 public datasets under **leave-one-dataset-out**; accuracy drops a lot on unseen datasets, worst when **fonts differ**; no single model wins everywhere | No South Asian or non-Latin plates in the protocol |
| Laroca et al., *A First Look at Dataset Bias in License Plate Recognition* — [arXiv 2208.10657](https://arxiv.org/pdf/2208.10657v2.pdf) | 2022 | A simple classifier guesses a plate's source dataset with >95% accuracy, so within-dataset scores overestimate real-world performance | Same as above |
| *Advancing Multinational LPR Through Synthetic and Real Data Fusion* — [arXiv 2601.07671](https://arxiv.org/html/2601.07671v1) | 2026 | Compares template, character-permutation and GAN synthesis; large-scale synthetic data helps both intra- and cross-dataset | Regions covered need checking; Urdu unlikely |
| CycleGAN plate generation + fine-tuning — [arXiv 1808.08410](https://arxiv.org/pdf/1808.08410v1.pdf) | 2018 | Pretrain on generated plates, fine-tune on few real plates | Older backbones |
| *BLPR: Robust LPR via Confidence-Driven VLM Fallback* — [arXiv 2604.09927](https://arxiv.org/pdf/2604.09927) | 2026 | Routes low-confidence reads to a vision-language model; notes synthetic data is tested only in limited regional contexts | Latin American plates |
| *Robust Bangla LPR Using YOLO and Vision-Language OCR* — [arXiv 2603.10267](https://arxiv.org/pdf/2603.10267) | 2026 | Closest regional analogue: non-Latin South Asian script + VLM OCR | Bangla, not Urdu |
| Artificial Mercosur plates dataset — [PMC7736924](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7736924/) | 2020 | Synthesises a new plate standard by overwriting old plates in real images | Template for generating Pakistani formats |

### 1.2 Pakistani plates specifically

| Work | Data | Public? | Notes |
|---|---|---|---|
| *Deep Learning Approach for Localization and Recognition of Pakistani Vehicle License Plates* — [Sensors 21(22):7696, 2021](https://www.mdpi.com/1424-8220/21/22/7696) | ~6,000 images | Appears **not released** | Authors state no public Pakistani plate dataset existed; CNN + BiLSTM recogniser; Urdu not handled |
| *Development of ANPR Framework for Pakistani Vehicle Number Plates* — [Complexity 2021](https://onlinelibrary.wiley.com/doi/10.1155/2021/5597337) | 900 images | No | YOLOv4, 99.5% mAP on a small custom set — within-dataset only |
| Usama, Anwar, Anwar & Anwar (COMSATS Attock), *Vehicle and License Plate Recognition with Novel Dataset for Toll Collection* (DVLPD) — [arXiv 2202.05631](https://ar5iv.labs.arxiv.org/html/2202.05631) | 10k toll-plaza images; 6 vehicle types (bus, car, carry van, van, truck type-1/type-2 by axle); plate and character boxes, 36 classes (0–9, A–Z) | **Partially.** The paper says "dataset and training codes are available" at [VT-LPR](https://github.com/usama-x930/VT-LPR). As checked on 2026-12-09, the repo holds code, a GUI, model weights on Google Drive and **only 45 sample images**. I found no link to the full 10k set. | See §1.2.1 |
| ⚠️ Open-source repos — [twinstack-studio/anpr](https://github.com/twinstack-studio/anpr), [saimtec ANPR](https://github.com/saimtec/Pakistani-Automatic-Number-Plate-Recognition---ANPR-), [Kaggle plates](https://www.kaggle.com/datasets/zakirkhanaleemi/pakistani-car-number-plates-data/data) | ~1.6k merged images (Roboflow, CC BY 4.0) | Yes | Self-reported scores on ~189 test images; EasyOCR; Urdu explicitly left as future work |

#### 1.2.0 P-LPCD (found 2026-12-09, affects contribution 2)

*Punjab Pakistan Synthetic and Real License Plate Character Datasets* (Mohamed Rafi, Mohamed Buhary & Ishaq Khan, 2025) — [Zenodo 10.5281/zenodo.17182320](https://doi.org/10.5281/zenodo.17182320), [GitHub](https://github.com/mhdatheek136/P-LPCD), CC BY 4.0.

- **PS-LPCD:** 40k synthetic plates from **4 official Punjab templates**, with noise, blur and lighting changes, plus a public generator.
- **PR-LPCD:** 650 real Punjab plates (500 train / 150 test).
- **Labels:** YOLO boxes per character.

**Checked by hand (2026-12-09, after downloading PR-LPCD and reading the generator code):**
- **Classes:** 37 = A–Z, 0–9 and the word "PUNJAB". **No Urdu class.**
- **Synthetic set:** the generator mostly makes **motorbike** plates (front and back, old and new designs) plus one car-back template.
- **Real set:** 650 plates, 5,581 character boxes, 6–11 characters per plate.
- **Strong letter imbalance:** L (614) and E (583) dominate, while T (2), I (4), U (4) and Q (5) are almost missing. That points to mostly Lahore registrations (LE/LEA/LEB...), so a model trained on it will likely fail on other cities' codes. This is a measurable bias to report.

**Effect on our gaps:**
- **Synthetic-to-real for Pakistan has now been done for Punjab.** Contribution 2 must narrow to what P-LPCD doesn't cover:
  - other provinces (Sindh, KP, Balochistan, ICT) and old or non-standard plates
  - **Urdu text**
  - a cross-dataset evaluation
- P-LPCD becomes a **baseline to beat** and a free pretraining source.
- **Gaps 1, 3 and 4 still stand:** PR-LPCD is small (650) and Punjab-only, and there's still no bilingual benchmark or quantization study.

#### 1.2.1 DVLPD read in full (closest prior work)

Read from the ar5iv HTML on 2026-12-09. About 58% of the text was fetched verbatim and the rest was summarised. The arXiv PDF was too large to fetch, so numbers marked *(summary)* need checking against it.

- **Setting:** toll-plaza surveillance cameras, dusty highway conditions. One capture context; day/night split and locations are not stated.
- **Pipeline:** three cascaded detectors (Vehicle-Net → LP-Net → CR-Net). Compares YOLOv2/v3/v4, Tiny YOLOv3/v4 and Faster R-CNN, and deploys on a Raspberry Pi 4.
- **Results (abstract, mAP@0.5, YOLOv4 / Tiny YOLOv4):**
  - vehicle type: 98.8 / 97.1
  - plate detection: 98.5 / 97.4
  - plate reading: 98.3 / 93.7
  - Raspberry Pi latency, YOLOv4 vs Tiny *(summary)*: 7.1 s vs 0.95 s per image
- **Evaluation:** random 80/20 splits *(summary)*, within the dataset only. **No cross-dataset test.**
- **Urdu:** **not mentioned.** Characters are limited to 0–9 and A–Z.
- **Provinces and formats:** not specified. Single- and double-row plates and "Applied for" plates appear in the data.
- **Stated limitations:** clutter, non-uniform fonts and plate positions, dust or mud occlusion, damaged or missing plates. Trucks are hardest *(summary)*.

**Effect on our gaps:** all four gaps in §1.4 still stand.
- DVLPD is the best prior Pakistani set, but it is Latin-only, comes from one context and is effectively unavailable in full.
- It is a **natural baseline**: train on our data and test on its 45 public sample images, and ask the authors for the full set to run a proper cross-dataset test.
- Its vehicle classes based on axle count match toll pricing, so reuse that class scheme for compatibility.

### 1.3 Urdu text recognition (needed for bilingual plates)

- *From Press to Pixels: Evolving Urdu Text Recognition* — [arXiv 2505.13943](https://arxiv.org/pdf/2505.13943)
- *Bilingual Urdu and English Text in Natural Scene Images (CNN-RNN + CTC)* — [PMC12390122](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12390122/) — reports ~98.5% Urdu character accuracy on scene text, but no quantization or plate setting.
- Urdu Nasta'liq recognition with MDLSTM — [PMC5122597](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5122597/)

### 1.4 Gap

1. **No public, sizeable Pakistani plate benchmark.** Existing sets are small (0.9k–10k), mostly unreleased, and evaluated within-dataset only.
2. **Nobody has run Laroca's cross-dataset protocol on South Asian plates.** We don't know how much accuracy world-class models lose on Pakistani fonts and formats.
3. **Bilingual Urdu + English plates are unaddressed.** Every Pakistani ALPR work found skips Urdu text.
4. Synthetic generation is shown to help cross-domain LPR, but has not been tested for a non-Latin, multi-format country like Pakistan.

---

## 2. Multi-Object Tracking in Dense, Mixed Traffic

| Work | Year | What it does | Limitation |
|---|---|---|---|
| METEOR — [arXiv 2109.07648](https://arxiv.org/html/2109.07648v3) | 2021–23 | Hyderabad (India), >1000 clips, 2M frames, 13M boxes; best 2D detection mAP only **8.3** | **Ego-vehicle** camera, not fixed roadside CCTV |
| IDD-X — [arXiv 2404.08561](https://arxiv.org/pdf/2404.08561) | 2024 | 697K boxes, 9K important-object tracks in Indian traffic | Aimed at explanation, not MOT benchmarking |
| DriveIndia — [arXiv 2507.19912](https://arxiv.org/html/2507.19912v1) | 2025 | 67k images, 24 classes | Detection only, no tracking |
| RoadTrack — [arXiv 1906.10712](https://arxiv.org/pdf/1906.10712) | 2019 | Tracking in dense heterogeneous traffic (TRAF dataset: China, India) | Predates ByteTrack / BoT-SORT era |

### Gap

- Dense South Asian traffic is clearly **hard** (METEOR's 8.3 mAP), but the datasets are **ego-view driving footage**.
- I found **no public benchmark of modern trackers (ByteTrack, BoT-SORT, OC-SORT) on fixed roadside or highway CCTV in mixed South Asian traffic.** That is the setting for tolling and Safe City cameras. This claim still needs a deeper check on Google Scholar, including AI City Challenge papers.

---

## 3. Monocular Vehicle Speed Estimation

| Work | Year | Result | Limitation |
|---|---|---|---|
| BrnoCompSpeed — [project page](https://medusa.fit.vutbr.cz/traffic/research-topics/traffic-camera-calibration/brnocompspeed/) | IEEE T-ITS 2018 | 18 × ~1h full-HD videos, LiDAR ground truth; reviews calibration methods | Czech roads, European vehicles |
| Sochor et al., 3D bounding-box alignment — [arXiv 1702.06451](https://arxiv.org/pdf/1702.06451) | CVIU 2017 | Auto scale inference, **1.10 km/h** mean error | Scale comes from known 3D vehicle models — European fleet |
| Revaud & Humenberger, *Robust Automatic Monocular Speed Estimation* — [ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Revaud_Robust_Automatic_Monocular_Vehicle_Speed_Estimation_for_Traffic_Surveillance_ICCV_2021_paper.pdf) | 2021 | Off-the-shelf detection + tracking; classical calibration struggles on low-quality CCTV | Evaluated on BrnoCompSpeed |
| Roadside calibration via structure tensor + vanishing points — [Electronics 2026](https://doi.org/10.3390/electronics15143215) | 2026 | 5.31% calibration error, **1.79 km/h** speed error on BrnoCompSpeed | Same dataset |
| Calibration-free keypoint + optical-flow speed estimation — [arXiv 2608.16785](https://arxiv.org/pdf/2608.16785) | 2026 | No intrinsic or extrinsic calibration needed | Needs check of datasets used |

### Gap

- Almost all evaluation is on **one European dataset**.
- Scale-from-vehicle methods assume European car dimensions. A **local vehicle-dimension prior** (Suzuki Mehran or Alto, Toyota Corolla, Hiace, rickshaws, trucks) is untested.
- There is **no ground-truth speed dataset for Pakistani roads.** You can create a small one with a GPS-logged test car.

---

## 4. Driver Monitoring (optional module, for Motive-type roles)

| Work | Finding |
|---|---|
| Drowsiness detection systematic review — [Applied Sciences 15(16):9018](https://www.mdpi.com/2076-3417/15/16/9018) | Datasets often lack **demographic and contextual diversity** |
| GAN-based bias remediation — [arXiv 1912.12123](https://arxiv.org/html/1912.12123) | Public drowsiness sets cover only some ethnic groups; models fail to generalise |
| Cross-view cross-modal domain adaptation for DMS — [arXiv 2511.12196](https://arxiv.org/pdf/2511.12196) | Camera viewpoint shift is a major failure source |
| Multimodal DMS review — [ResearchGate](https://www.researchgate.net/publication/405976045_Next-Generation_Driver_Monitoring_Systems_A_Review_of_Multimodal_Detection_of_Distraction_Drowsiness_and_Sudden_Medical_Conditions) | Calls cross-dataset generalisation a central open problem; ResNet18 drops from ~100% to 84.8% on another dataset |

### Gap

- There is no South Asian in-cabin evaluation: dupatta or shalwar occlusion, strong sun, low-cost dashcams.
- This module is the lowest-priority research thread, but a **robustness evaluation** is cheap and directly relevant to fleet-safety companies.

---

## 5. Edge Deployment: Quantization and Non-Latin OCR

| Work | Finding |
|---|---|
| QEST, quantized scene-text detector — [ACM 10.1145/3526217](https://dl.acm.org/doi/full/10.1145/3526217) | FP32 → INT8 **significantly degrades** detection, evaluated on Arabic among other scripts |
| ⚠️ [Arabic handwriting OCR repo](https://github.com/Smaail0/handwriting-reader) | KHATT CER 10.20% (FP32) → 11.22% (INT8 static) → 10.43% (INT8 dynamic) |

### Gap

- I found **no benchmark of INT8 or FP16 scene-text or plate recognition for Urdu on Jetson-class hardware.** Cursive Nasta'liq strokes are plausibly more sensitive to quantization than Latin glyphs. This is a measurable, publishable hypothesis.

---

## 6. Research Contributions, Ranked

| Rank | Contribution | Novelty (from this review) | Effort |
|---|---|---|---|
| **1** | **PK-ALPR benchmark:** public, bilingual (Urdu + English), multi-province, day/night, cars, bikes and rickshaws, with a leave-one-dataset-out evaluation of SOTA recognisers following Laroca et al. | High: no public set of this kind exists | Data collection + labelling (≈ 4–8 weeks) |
| **2** | **Closing the domain gap:** Pakistani-format synthetic plate generator + few-shot fine-tuning; report error reduction vs. models trained on world datasets | Medium–high: synthesis is known, but not for Pakistani or Urdu plates | 3–4 weeks |
| **3** | **Quantization sensitivity of Urdu plate OCR** on Jetson Orin Nano / CPU (FP32 vs FP16 vs INT8, per-script error) | High and cheap: no prior benchmark found | 1–2 weeks |
| 4 | Speed estimation with a **local vehicle-dimension prior** + small GPS-ground-truth Pakistani set | Medium | 3 weeks |
| 5 | Tracker benchmark (ByteTrack / BoT-SORT / OC-SORT) on **fixed-CCTV mixed traffic** | Medium: needs a deeper check first | 2–3 weeks |
| 6 | Driver-monitoring robustness for South Asian conditions | Medium | 2–3 weeks |

**Recommended paper:** combine contributions **1 + 2 + 3** into one paper titled *"PK-ALPR: A Bilingual Benchmark and Cross-Domain Study of License Plate Recognition for Pakistan."* It has a dataset, a method, an edge study and a clear gap backed by citations.
- Target venues: a CVPR or ICCV workshop (AI City Challenge, or the Workshop on Computer Vision in the Wild), WACV, ICIP, VISAPP (where Laroca's cross-dataset paper appeared) or IEEE Access.
- Put it on arXiv first.

---

## 7. Next Verification Steps

- [x] Read DVLPD (arXiv 2202.05631). It has no Urdu and no cross-dataset test, and the full dataset isn't downloadable. See §1.2.1.
- [ ] Email the DVLPD corresponding author (Hafeez Anwar, COMSATS Attock) to ask for the full 10k dataset for cross-dataset evaluation.
- [ ] Check the year-by-year numbers *(summary)* in §1.2.1 against the arXiv PDF.
- [ ] Search Google Scholar for 2024–2026 "Pakistani license plate" and "Urdu license plate" papers, especially IEEE Xplore and conferences in Pakistan.
- [ ] Check the AI City Challenge (2022–2026) tracks for fixed-camera tracking in mixed traffic.
- [ ] Confirm the dataset regions in arXiv 2601.07671 and arXiv 2604.09927.
- [ ] Check legal and ethical requirements for collecting plate data (blur faces, and get permission for private footage).
