# StreetAtlas

Estimate where a street photograph was taken using visual features. Both applications run locally on CPU.

## V6 · GeoCLIP and regional comparison

**[Install and run V6](V6.md)** · [Open the source](app6.py)

GeoCLIP proposes 100 candidate locations. StreetAtlas combines them with two regional classifiers. Optional checks include StreetCLIP country prompts, EasyOCR sign reading, DINOv2 landmarks, SegFormer terrain analysis and OpenCV reference matching.

![StreetAtlas V6 location workspace](V6.png)

The public V6 application works without the original FAISS index. The [V6 guide](V6.md) covers both retrieval modes, optional downloads, local benchmarking and privacy settings.

## Lightweight classifier dashboard

Use the instructions below for the smaller single-environment app. Its benchmark measures the regional classifiers only. V6 has not been evaluated on the full 5,000-image comparison.

![StreetAtlas photo uploader and validation dashboard](Regional.png)

## What the results mean

The default **Regional MLP** uses a larger classifier already trained in the StreetAtlas V2 experiments. Select **Original linear** in the dashboard to compare the earlier release.

| Model | Cells | Country accuracy | Median error | Mean error | GeoScore |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original linear](metrics.csv) | 200 | 37.84% | 1,413 km | 3,697 km | 2,032 |
| [Regional MLP](regional-metrics.csv) | 1,000 | **52.48%** | **681 km** | **2,941 km** | **2,648** |

Both saved evaluations use the same 5,000 image IDs and ground truth. The newer model got 732 more countries right and reduced median error by 51.8%. The comparison covers the complete models, including differences in training data and cell count.

For a packaging check, both classifiers were run again on 512 cached test embeddings. All country predictions matched their saved results. The largest coordinate discrepancy was under 10 metres. This subset is part of the original test set, not an independent evaluation.

## Install and run

Use 64-bit Python 3.11 or 3.12 and Git. Alternatively, download the ZIP from GitHub, extract it and open a terminal in the folder containing app.py. Skip the first two commands if using the ZIP.

~~~sh
git clone https://github.com/VYOM-5894/StreetAtlas.git
cd StreetAtlas
~~~

**Windows PowerShell**

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
~~~

**Linux x86-64 or Apple Silicon**

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0
python -m pip install -r requirements.txt
python check.py
python -m streamlit run app.py --server.address 127.0.0.1
~~~

Open [localhost:8501](http://localhost:8501) or the URL printed by Streamlit. Stop with Ctrl+C. To restart, run the last command again from the project folder with the same environment.

## Try a photo

1. Check that the dashboard shows 5,000 test images. Choose a JPG, PNG or WebP working copy with visible streets, buildings or landscape.
2. Allow internet access on first inference to cache [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). No training dataset or API key is required.
3. Review the country code, approximate coordinates and leading cell score. Enable the map only if requests to external tile providers are acceptable.
4. Expand **Most frequent country errors** to inspect common mistakes.

If the model fails to load, check access to Hugging Face and available disk space. If regional.npz or best.npz is missing, restore it from this repository and launch from the project root. For a busy port append `--server.port 8502` to the launch command.

## How it works

Pillow corrects photo orientation. CLIP converts RGB pixels to a normalized 512-dimensional vector. The default neural network uses two hidden layers of 1,024 and 512 units to score 1,000 geographic cells. The original linear classifier remains available. StreetAtlas combines centers from the top five cells within 500 km of the leader. The country comes from the leading cell’s majority label. Its score is not a calibrated probability that the coordinates are correct.

## Forensic department applications

- **Photo triage.** Suggest broad regions to research when a submitted image lacks location metadata.
- **Claim review.** Compare the suggested region with an alleged location. A mismatch can prompt a second look at road markings, signage and landmarks.
- **Analyst training.** Use known-location photographs to measure errors and document when visual geolocation fails.

Preserve originals, analyze authorized copies and record the model version, input hash and output separately. Inference runs locally. Keep maps off for sensitive work. Independently corroborate every lead. A prediction cannot establish an address, prove someone was present or exclude a location.

## Training and experimental code

See [the CPU training guide](START.md) for OSV-5M data preparation, training and evaluation. The training guide builds new linear models. The MLP is provided for inference with its saved weights and does not require a FAISS index. Data credit goes to Astruc et al., [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), CC BY-SA 4.0.

[V6-source.zip](V6-source.zip) is the historical source snapshot. Use [app6.py](app6.py) and the [V6 guide](V6.md) for the current implementation.
