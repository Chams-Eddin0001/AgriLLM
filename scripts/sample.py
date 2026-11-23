"""
Sample text continuations from an AgriLLM checkpoint.

Usage:
    python scripts/sample.py --checkpoint checkpoints/v1/best.pt --run-name v1
    python scripts/sample.py --checkpoint checkpoints/v2/best.pt --run-name v2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.inference.generator import AgriGenerator

PROMPTS = [
    # Language, prompt text
    ("ar", "الزيتون"),
    ("ar", "ري النخيل"),
    ("fr", "L'olivier est"),
    ("fr", "La tomate"),
    ("en", "Olive fruit fly"),
    ("en", "Drip irrigation"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample text continuations from an AgriLLM checkpoint")
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file")
    ap.add_argument("--tokenizer-dir", default="data/tokenizer", help="Path to tokenizer directory")
    ap.add_argument("--run-name", default="v1", help="Run name identifier (e.g. v1, v2)")
    ap.add_argument("--output", default=None, help="Custom output path (default: data/evaluation/samples_<run>.txt)")
    ap.add_argument("--num-samples", type=int, default=3, help="Continuations per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=80, help="Max tokens to generate per continuation")
    ap.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for generation")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    generator = AgriGenerator.from_checkpoint(
        checkpoint_path=ckpt_path,
        tokenizer_dir=args.tokenizer_dir,
        device="cpu",
    )

    out_path = Path(args.output) if args.output else Path(f"data/evaluation/samples_{args.run_name}.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    header = f"=== AgriLLM Text Generation Samples (Run: {args.run_name}, Checkpoint: {ckpt_path.name}) ==="
    lines.append(header)
    lines.append(f"Temperature: {args.temperature} | Max new tokens: {args.max_new_tokens} | Seed: {args.seed}\n")
    print(header)

    for lang, prompt in PROMPTS:
        prompt_header = f"--- [{lang.upper()}] Prompt: {prompt!r} ---"
        lines.append(prompt_header)
        print(f"\n{prompt_header}")

        for sample_idx in range(args.num_samples):
            # Deterministic variation per sample using (seed + sample_idx)
            current_seed = args.seed + sample_idx * 1000
            result = generator.generate(
                prompt=prompt,
                lang=lang,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                seed=current_seed,
            )
            continuation = result["text"]
            full_text = prompt + continuation
            sample_block = f"Sample {sample_idx + 1} ({result['new_tokens']} new tokens, eos={result['stopped_by_eos']}):\n{full_text.strip()}\n"
            lines.append(sample_block)
            print(sample_block)

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n✓ Saved samples to {out_path}")


if __name__ == "__main__":
    main()
