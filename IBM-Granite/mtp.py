from pathlib import Path
from safetensors import safe_open

for sf in Path("./AutoRound/local_model-w4g32/auto-gptq").glob("*.safetensors"):
    with safe_open(sf, framework="pt", device="cpu") as f:
        mtp_keys = [(k, f.get_tensor(k).dtype) for k in f.keys() if "mtp" in k.lower()]
        if mtp_keys:
            print(f"{sf.name}: {len(mtp_keys)} MTP tensors | sample: {mtp_keys[:3]}")