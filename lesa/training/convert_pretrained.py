import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser(
        description="Convert Sa2VA-8B weights for LESA training."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("pretrained/Sa2VA-8B.pth"))
    args = parser.parse_args()
    index = json.loads((args.source / "model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        for key, tensor in load_file(args.source / shard).items():
            if key.startswith(("vision_model.", "language_model.", "mlp1.")):
                key = "mllm.model." + key
            key = key.replace(".g_weight", ".gamma")
            state[key] = (
                tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    print(f"Saved training initialization to {args.output}")


if __name__ == "__main__":
    main()
