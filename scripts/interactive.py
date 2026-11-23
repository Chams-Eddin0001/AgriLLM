"""
Interactive CLI for testing AgriLLM text generation.

Usage:
    # Single prompt:
    python scripts/interactive.py --prompt "الزيتون في تونس" --lang ar
    python scripts/interactive.py --prompt "La culture de la tomate" --lang fr
    python scripts/interactive.py --prompt "Drip irrigation in arid soils" --lang en

    # Interactive session (type any prompt and see continuations):
    python scripts/interactive.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.inference.generator import AgriGenerator


def detect_language(text: str) -> str:
    """Simple heuristic to detect Arabic vs Latin prompts."""
    arabic_chars = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    if arabic_chars > len(text) * 0.2:
        return "ar"
    # Basic French detection (accents or frequent French words)
    fr_markers = {"le", "la", "les", "des", "du", "de", "un", "une", "est", "et", "dans", "en", "pour"}
    words = text.lower().split()
    if any(c in text for c in "éèêàâçùîô") or any(w in fr_markers for w in words):
        return "fr"
    return "en"


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive AgriLLM Text Generation")
    ap.add_argument(
        "--checkpoint",
        default="checkpoints/colab_v2/best.pt",
        help="Path to checkpoint (default: checkpoints/colab_v2/best.pt)",
    )
    ap.add_argument("--tokenizer-dir", default="data/tokenizer", help="Path to tokenizer directory")
    ap.add_argument("--prompt", default=None, help="Prompt text (if omitted, starts interactive mode)")
    ap.add_argument("--lang", default=None, choices=["ar", "tn", "fr", "en"], help="Language code")
    ap.add_argument("--max-tokens", type=int, default=80, help="Max new tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.75, help="Sampling temperature (default: 0.75)")
    ap.add_argument("--top-k", type=int, default=40, help="Top-K sampling (default: 40)")
    ap.add_argument("--top-p", type=float, default=0.92, help="Top-P nucleus sampling (default: 0.92)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (optional)")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        # Fallback to last.pt or v1 if colab_v2 doesn't exist
        fallback = Path("checkpoints/v1/best.pt")
        if fallback.exists():
            ckpt_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"\n=======================================================")
    print(f"  🌿 AgriLLM Interactive Text Generator")
    print(f"  Checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
    print(f"=======================================================\n")
    print("Loading model and tokenizer...")
    t0 = time.time()
    generator = AgriGenerator.from_checkpoint(
        checkpoint_path=ckpt_path,
        tokenizer_dir=args.tokenizer_dir,
        device="cpu",
    )
    print(f"✓ Model loaded in {time.time() - t0:.2f} seconds.\n")

    def run_generation(prompt: str, lang: str | None):
        if not lang:
            lang = detect_language(prompt)
        print(f"\n[Language: <{lang}> | Temp: {args.temperature} | Max tokens: {args.max_tokens}]")
        print(f"Prompt: {prompt}\n--- Continuation ---")
        t_start = time.time()
        res = generator.generate(
            prompt=prompt,
            lang=lang,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        elapsed = time.time() - t_start
        continuation = res["text"]
        full_text = prompt + continuation
        print(full_text.strip())
        print(f"\n--------------------")
        tokens_sec = res["new_tokens"] / max(0.01, elapsed)
        print(f"Generated {res['new_tokens']} tokens in {elapsed:.2f}s ({tokens_sec:.1f} tokens/sec | eos={res['stopped_by_eos']})\n")

    if args.prompt:
        run_generation(args.prompt, args.lang)
        return

    # Interactive loop
    print("Enter your agricultural prompt (Arabic, French, or English).")
    print("Commands:")
    print("  'exit' or 'quit' : Stop")
    print("  '/temp 0.8'     : Change temperature")
    print("  '/tokens 100'   : Change max tokens")
    print("  '/lang ar|fr|en': Set language override\n")

    current_lang = args.lang
    while True:
        try:
            user_input = input("🌾 Prompt > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        if user_input.startswith("/temp "):
            try:
                args.temperature = float(user_input.split()[1])
                print(f"Temperature set to {args.temperature}")
            except Exception:
                print("Invalid temperature")
            continue
        if user_input.startswith("/tokens "):
            try:
                args.max_tokens = int(user_input.split()[1])
                print(f"Max tokens set to {args.max_tokens}")
            except Exception:
                print("Invalid tokens")
            continue
        if user_input.startswith("/lang "):
            val = user_input.split()[1]
            if val in ("ar", "tn", "fr", "en", "auto"):
                current_lang = None if val == "auto" else val
                print(f"Language set to {current_lang or 'auto-detect'}")
            else:
                print("Supported: ar, tn, fr, en, auto")
            continue

        run_generation(user_input, current_lang)


if __name__ == "__main__":
    main()
