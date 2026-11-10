# GPU server (runs on the NVIDIA machine on the LAN)

Copy this `gpu_server` folder to the GPU machine, then:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
python server.py
```

The first start downloads the YOLOE model, its text encoder and the Whisper model (internet needed once).
It listens on port 8765. Allow that port in the machine's firewall for the lab PC.

Check from the lab PC: open `http://<gpu-machine-ip>:8765/health` in a browser.
Then put `http://<gpu-machine-ip>:8765` into `organiser/config/settings.yaml` → `gpu_server`.

Options (environment variables):
- `DETECT_MODEL=yoloe-11l-seg.pt` (default; open-vocabulary detection with outlines). If YOLOE fails to load,
  try `yolov8x-worldv2.pt` (boxes only, so grasp angles are less accurate).
- `WHISPER_MODEL=small.en` (default). `medium.en` is more accurate but slower.
- `DEVICE=auto` (default: the GPU when there is one), `cpu`, or `cuda:0`.
- `IMGSZ=640` (default). `960` finds small parts better, at about twice the time.
- `PORT=8765`.

## No GPU machine? Run it on the lab PC itself (CPU only)

Slower (about 1-2 s per picture instead of ~0.05 s) but it works, and it is free:

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv-gpu\Scripts\python.exe -m pip install -r gpu_server\requirements.txt
$env:DEVICE="cpu"; $env:DETECT_MODEL="yoloe-11s-seg.pt"; $env:WHISPER_MODEL="base.en"
.\.venv-gpu\Scripts\python.exe gpu_server\server.py
```

Then set `gpu_server: http://localhost:8765` in `organiser/config/settings.yaml`, and `perception.period_s: 2.0`.
