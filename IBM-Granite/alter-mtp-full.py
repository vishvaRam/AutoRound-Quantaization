import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC_DIR = Path("./local_model")
BASE_EXPORT_DIR = Path("./Going-to-Alter/local_model-w4g32")


def load_original_mtp(src_dir: Path) -> dict[str, torch.Tensor]:
    src_mtp: dict[str, torch.Tensor] = {}
    for sf in sorted(src_dir.glob("*.safetensors")):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    src_mtp[k] = f.get_tensor(k)
    if not src_mtp:
        raise RuntimeError(f"No mtp.* tensors found in {src_dir}")
    return src_mtp


def build_mtp_bf16_names(num_mtp_layers: int = 3) -> list[str]:
    names: list[str] = []
    suffixes = (
        "eh_proj",
        "mtp_block.self_attn.q_proj",
        "mtp_block.self_attn.k_proj",
        "mtp_block.self_attn.v_proj",
        "mtp_block.self_attn.qkv_proj",
        "mtp_block.self_attn.o_proj",
        "mtp_block.mlp.gate_proj",
        "mtp_block.mlp.up_proj",
        "mtp_block.mlp.gate_up_proj",
        "mtp_block.mlp.down_proj",
    )
    for i in range(num_mtp_layers):
        for suffix in suffixes:
            names.append(f"mtp.layers.{i}.{suffix}")
            names.append(f"model.layers.{i}.{suffix}")
    return names


def patch_export_dir(dst_dir: Path, src_mtp: dict[str, torch.Tensor]) -> None:
    print(f"\n=== Patching {dst_dir} ===")

    # 1. Strip any quantized/old mtp.* keys (qweight, qzeros, scales, g_idx, weight) from all shards
    for sf in sorted(dst_dir.glob("*.safetensors")):
        tensors = load_file(sf)
        mtp_keys = [k for k in tensors if k.startswith("mtp.")]
        if mtp_keys:
            for k in mtp_keys:
                del tensors[k]
            if tensors:
                save_file(tensors, sf)
            else:
                sf.unlink()
            print(f"  Stripped {len(mtp_keys)} old/quantized MTP keys from {sf.name}")

    # 2. Save clean BF16 MTP tensors into model_extra_tensors.safetensors
    extra_path = dst_dir / "model_extra_tensors.safetensors"
    extra_tensors = load_file(extra_path) if extra_path.exists() else {}
    extra_tensors.update(src_mtp)
    save_file(extra_tensors, extra_path)
    print(f"  Saved {len(src_mtp)} BF16 MTP tensors to {extra_path.name}")

    # 3. Rebuild model.safetensors.index.json from actual shards on disk
    index_path = dst_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = {}
        total_size = 0
        for sf in sorted(dst_dir.glob("*.safetensors")):
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = sf.name
                    t = f.get_tensor(k)
                    total_size += t.numel() * t.element_size()
        index_path.write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2)
        )
        print(f"  Rebuilt {index_path.name} ({len(weight_map)} total keys)")

    # 4. Patch config.json so vLLM loads TransformersForMTP in BF16 across all loaders
    cfg_path = dst_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    qcfg = cfg.get("quantization_config", {})
    quant_method = qcfg.get("quant_method", "")

    # Add ignore patterns for compressed-tensors / AutoGPTQ loaders
    for key in ("ignore", "modules_to_not_convert"):
        if key in qcfg and isinstance(qcfg[key], list):
            for pat in ("mtp", "mtp.*", "model.layers.0", "model.layers.1", "model.layers.2"):
                if pat not in qcfg[key]:
                    qcfg[key].append(pat)

    if quant_method == "compressed-tensors":
        qcfg.setdefault("ignore", [])
        for pat in ("mtp", "mtp.*", "re:^mtp\\..*", "re:^model\\.layers\\.[0-2]\\..*"):
            if pat not in qcfg["ignore"]:
                qcfg["ignore"].append(pat)

    # Add 16-bit BF16 entries to extra_config for AutoRound / INC loader
    if "extra_config" in qcfg or quant_method in ("auto-round", "inc", "gptq"):
        extra = qcfg.setdefault("extra_config", {})
        # Remove any stale quantized mtp.* entries first
        extra = {k: v for k, v in extra.items() if not k.startswith("mtp")}
        bf16_spec = {"bits": 16, "data_type": "bfloat16", "group_size": -1, "sym": True}
        for name in build_mtp_bf16_names(num_mtp_layers=3):
            extra[name] = bf16_spec
        qcfg["extra_config"] = extra

    # Restrict block_name_to_quantize strictly to text_model decoder layers
    if "block_name_to_quantize" in qcfg and isinstance(qcfg["block_name_to_quantize"], list):
        qcfg["block_name_to_quantize"] = [
            b for b in qcfg["block_name_to_quantize"] if b.startswith("model.text_model")
        ]

    cfg["quantization_config"] = qcfg
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"  Patched {cfg_path.name} (quant_method={quant_method!r})")


def main() -> None:
    src_mtp = load_original_mtp(SRC_DIR)
    print(f"Loaded {len(src_mtp)} original BF16 MTP tensors from {SRC_DIR}")

    target_dirs = sorted(p.parent for p in BASE_EXPORT_DIR.rglob("config.json"))
    if not target_dirs:
        raise FileNotFoundError(f"No exported model folders found under {BASE_EXPORT_DIR}")

    for dst_dir in target_dirs:
        patch_export_dir(dst_dir, src_mtp)


if __name__ == "__main__":
    main()