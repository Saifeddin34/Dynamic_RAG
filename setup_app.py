"""One command to set everything up and start the app:   python setup_app.py

Installs packages into the Python you are already using (no virtual environment),
downloads the models and the demo data, then starts the app.

Options:  --no-run       do everything except starting the app
          --legacy-gpu   force the old-GPU PyTorch build (Maxwell/Pascal/Volta)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
PY = sys.executable


def run(cmd):
    print(">", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def gpu_compute_cap():
    """NVIDIA GPU compute capability (5.0 = Maxwell), or None if unknown."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def install_torch():
    cc = gpu_compute_cap()
    if "--legacy-gpu" in sys.argv or (cc is not None and cc < 7.5):
        print(f"Older GPU (compute capability {cc}): installing PyTorch 2.14 / CUDA 12.6.")
        run([PY, "-m", "pip", "install", "torch==2.14.0", "torchvision==0.29.0",
             "--index-url", "https://download.pytorch.org/whl/cu126"])
    else:
        run([PY, "-m", "pip", "install", "torch", "torchvision"])


def main():
    install_torch()
    run([PY, "-m", "pip", "install", "-r", "requirements.txt"])
    run([PY, "-c", "import torch; print('CUDA available:', torch.cuda.is_available())"])

    for script in ("deployment.download_models", "deployment.download_demo_data"):
        try:
            run([PY, "-m", script])
        except subprocess.CalledProcessError:
            print(f"{script} failed (check your internet). Retry later with: python -m {script}")

    if "--no-run" in sys.argv:
        print("\nDone. Start with:  streamlit run app.py")
        return
    run([PY, "-m", "streamlit", "run", "app.py"])


if __name__ == "__main__":
    main()
