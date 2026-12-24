# StreetAtlas

Estimate the region shown in a street photograph from visual clues, even when GPS tags are missing. StreetAtlas runs on a CPU and includes a trained geographic classifier and its evaluation report.

![StreetAtlas photo uploader and validation dashboard](StreetAtlas.png)

## What the results mean

On the bundled [5,000-image evaluation](metrics.csv), the model predicted the correct country **37.84%** of the time. Median distance error was **1,413 km** and mean error was **3,697 km**. These are results from the saved run. Performance on other cameras, scenes and regions may differ.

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

If the model fails to load, check access to Hugging Face and available disk space. If best.npz is missing, restore it from this repository and launch from the project root. For a busy port append `--server.port 8502` to the launch command.

## How it works

Pillow corrects photo orientation. CLIP converts RGB pixels to a normalized 512-dimensional vector. A linear classifier scores geographic cells. StreetAtlas combines centers from the top five cells within 500 km of the leader. The country comes from the leading cell’s majority label. Its score is not a calibrated probability that the coordinates are correct.

## Forensic department applications

- **Photo triage.** Suggest broad regions to research when a submitted image lacks location metadata.
- **Claim review.** Compare the suggested region with an alleged location. A mismatch can prompt a second look at road markings, signage and landmarks.
- **Analyst training.** Use known-location photographs to measure errors and document when visual geolocation fails.

Preserve originals, analyze authorized copies and record the model version, input hash and output separately. Inference runs locally. Keep maps off for sensitive work. Independently corroborate every lead. A prediction cannot establish an address, prove someone was present or exclude a location.

## Training and experimental code

See [the CPU training guide](START.md) for OSV-5M data preparation, training and evaluation. The bundled classifier is separate from new runs. Data credit goes to Astruc et al., [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), CC BY-SA 4.0.

[V6-source.zip](V6-source.zip) preserves the experimental comparison and terrain code separately. It requires the matching V2 locations.faiss index, geo.npz, linear.pt, mlp.pt, GeoCLIP environment and additional dependencies. These assets are outside the quick start. The metrics above apply only to the bundled CPU model.
