# Street Atlas | CPU training guide

Extract the ZIP and open a terminal in the folder containing run.py. Use 64-bit Python 3.11 or 3.12. No CUDA, GPU, notebook or cloud account is required. Use a fresh environment to avoid incompatible torchvision versions.

## 1. Install

Windows PowerShell (activation is optional if you replace python below with .\.venv\Scripts\python.exe)

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1

macOS or Linux

    python3.11 -m venv .venv
    source .venv/bin/activate

All platforms

    python -m pip install --upgrade pip

Windows or Linux x86-64

    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

Apple Silicon

    python -m pip install torch==2.8.0

Then on all platforms

    python -m pip install -r requirements.txt
    python check.py
    python run.py demo

The demo trains on imaginary data and writes practice/. It cannot locate photos. If torch is unavailable, python run.py demo --backend sklearn works with just numpy pandas scikit-learn threadpoolctl Pillow. Real CLIP extraction always requires torch.

## 2. Train from real images

    python run.py pipeline

This downloads the official train and test CSVs, one full ZIP for each split and the openai/clip-vit-base-patch32 model. Allow several GB of network traffic and disk space even for tiny limits. Check current file sizes at https://huggingface.co/datasets/osv5m/osv5m/tree/main before starting. Leave the archives zipped. Local copies can be placed in train.csv, test.csv, images/train/00.zip and images/test/00.zip and used with the separate commands below starting at extract.

The default run uses up to 2,048 randomly ordered training photos and 512 test photos. It holds out about 15% of training tiles for validation and fits 20 cells. This checks the workflow. Expect coarse guesses. A single archive can have uneven coverage.

Extraction prints images per second after each 256 images. Divide remaining images by that rate to estimate seconds left. If interrupted, rerun the same command. Completed chunks are reused. A partial last chunk can encode up to 255 extra photos, but the requested limit is applied when training. Try --batch 4 if memory is tight. Keep the same original archives, encoder and preprocessing for a cache. Rename cache/ before changing them.

## 3. Run individual stages or retry training

    python run.py download
    python run.py extract --batch 8
    python run.py train --cells 20 --epochs 30
    python run.py evaluate

Training starts fresh and replaces the run's checkpoint and reports. Use --run trial2 to preserve another experiment and pass the same name to evaluate and predict. Choose the highest validation GeoScore in history.csv. The code saves that epoch in best.npz. Compare metrics.csv with the most common cell. Country accuracy is a fraction. Inspect predictions.csv and confusions.csv for errors. Keep final test data separate from tuning. For experiments, use extract and train and compare validation curves before running evaluate once on your selected run.

## 4. Try your own image

    python run.py predict "street.jpg"
    python -m streamlit run app.py --server.address 127.0.0.1

Open the local address printed by Streamlit. Select a run and upload a street photograph. The encoder sees RGB pixels, with orientation corrected. It does not read GPS tags for prediction. The map uses online tiles. Stop the server with Ctrl+C.

## 5. Scale up gradually

    python run.py pipeline --limit 10000 --test-limit 1024 --cells 50 --run larger
    python run.py pipeline --archives 3 --limit 40000 --tests 5 --test-limit 50000 --cells 1000 --run global

Limits apply per archive and stop at available images. The second example is a large experiment with substantial downloads and potentially days of CPU work. Reuse the same archive counts and limits in individual commands. Check coverage and validation scores before increasing cell count. Each 100,000 float32 CLIP vectors uses 205 MB before temporary copies. This build targets subsets on 32 GB. Full 5M training would require streaming features and a larger disk budget.

Data credit goes to Astruc et al., OpenStreetView-5M, CC BY-SA 4.0. Review the dataset card and attribution requirements before redistribution. The repository includes a trained classifier. Images and the CLIP encoder are separate.


