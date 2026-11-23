"""
AgriLLM Tokenizer Training & Evaluation Script

Trains an 8,000-vocabulary Byte-Level BPE tokenizer from scratch on the
verified clean agricultural corpus and evaluates its performance across
all four languages (Arabic, Tunisian Derja, French, and English).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer, DEFAULT_SPECIAL_TOKENS


# Test benchmarks across all 4 languages for fertility, round-trip, and unseen handling
TEST_BENCHMARKS = {
    "ar": [
        "شجرة الزيتون المباركة في تونس تقاوم الجفاف في الساحل والوسط.",
        "تتطلب زراعة القمح الصلب تسميداً متوازناً بالأزوت والفوسفور.",
        "مكافحة اللفحة المتأخرة في محصول البطاطا تستدعي استخدام مبيدات فطرية وقائية عند ارتفاع الرطوبة.",
        "ذبابة ثمار الزيتون Bactrocera oleae تسبب ضرراً كبيراً لنسبة الحموضة في الزيت.",
        "تنتشر بساتين الحمضيات في منطقة الوطن القبلي الخصبة ذات التربة الرملية جيدة الصرف.",
    ],
    "tn": [
        "الصابة متاع الزيتون السنة برشا باهية ولازم نداويو الدودة باش ما تهلكش الغلة.",
        "في باجة وجندوبة، القمح الصلب متاعنا يحتاج أمونيتر باهي في وقت التفريع.",
        "زراعة المطيشة في البيوت المكيفة في سيدي بوزيد تستحق عين محلولة ديما على التوتا.",
        "البطاطا الماخرية في تونس تخاف برشا من التيباس والندى القوي في الصباح.",
        "البرتقال المالطي في نابل عندو شهرة عالمية والشهيلي يضرو برشا إذا ما فماش مصدات رياح.",
    ],
    "fr": [
        "L'irrigation déficitaire régulée de l'olivier optimise l'efficience de l'eau sans altérer la qualité de l'huile extra-vierge.",
        "La fertilisation azotée fractionnée du blé dur garantit un taux élevé de protéines semoulières.",
        "Le mildiou de la pomme de terre causé par Phytophthora infestans se propage par temps humide et doux.",
        "La mineuse de la tomate Tuta absoluta nécessite une stratégie de protection intégrée avec lâchers d'auxiliaires.",
        "La chlorose ferrique des agrumes sur sols calcaires est corrigée par des apports foliaires de fer chélaté Fe-EDDHA.",
    ],
    "en": [
        "Olive trees Olea europaea are remarkably adapted to arid and semi-arid Mediterranean climates.",
        "Durum wheat production requires split nitrogen applications to achieve superior grain vitreousness.",
        "Potato late blight caused by the oomycete Phytophthora infestans inflicts severe foliar necrosis.",
        "Integrated pest management of tomato pinworm Tuta absoluta combines pheromone traps and biocontrol.",
        "Citrus sinensis groves on calcareous soils frequently display leaf chlorosis requiring chelated iron.",
    ],
}


def train_and_evaluate_tokenizer():
    print("=" * 60)
    print("  AgriLLM Multilingual BPE Tokenizer Training & Evaluation")
    print("=" * 60)

    corpus_file = Path("data/processed/corpus_clean_all.jsonl")
    if not corpus_file.exists():
        raise FileNotFoundError(f"Missing processed corpus file: {corpus_file}. Run build_seed_corpus.py first.")

    # Load clean texts
    texts: list[str] = []
    with open(corpus_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                texts.append(doc["clean_text"])

    print(f"\n[1/4] Loaded {len(texts)} verified documents from {corpus_file}")

    # Initialize tokenizer with target vocab 8,000
    target_vocab = 8000
    tokenizer = AgriTokenizer(vocab_size=target_vocab)

    print(f"\n[2/4] Training BPE tokenizer from scratch (target vocab: {target_vocab:,})...")
    # Using min_frequency=1 on our seed corpus to learn all subword merges
    tokenizer.train_from_iterator(texts, vocab_size=target_vocab, min_frequency=1)
    actual_vocab = tokenizer.vocab_size

    print(f"  ✓ Training finished. Actual learned vocabulary size: {actual_vocab:,} tokens.")
    assert actual_vocab > 256, f"Vocabulary suspiciously small: {actual_vocab}"

    print("\n[3/4] Saving tokenizer artifacts to data/tokenizer/...")
    out_dir = Path("data/tokenizer")
    tokenizer.save(out_dir)
    print(f"  ✓ Saved tokenizer model to {out_dir / 'tokenizer.json'}")
    print(f"  ✓ Saved tokenizer config to {out_dir / 'tokenizer_config.json'}")

    print("\n[4/4] Evaluating across multilingual test benchmarks...")
    eval_results = tokenizer.evaluate(TEST_BENCHMARKS)

    print("\n" + "-" * 60)
    print("  Multilingual Evaluation Results")
    print("-" * 60)
    print(f"  Vocabulary size:           {eval_results['vocabulary_size']:,}")
    print(f"  Special tokens verified:   {eval_results['special_tokens_verified']} ✓")
    print(f"  Unknown tokens observed:   {eval_results['overall']['unk_tokens_observed']} (0.0% unk rate - byte fallback)")
    print(f"  Round-trip exact match:    {eval_results['overall']['roundtrip_accuracy_pct']}% ({eval_results['overall']['roundtrip_perfect_matches']}/{eval_results['overall']['total_samples']})")
    print(f"  Overall fertility:         {eval_results['overall']['tokens_per_word_fertility']} tokens/word")
    print(f"  Overall char efficiency:   {eval_results['overall']['tokens_per_character']} tokens/char")

    print("\n  Per-Language Breakdown:")
    for lang, metrics in eval_results["per_language"].items():
        lang_name = {
            "ar": "Arabic (MSA)",
            "tn": "Tunisian Derja",
            "fr": "French",
            "en": "English",
        }.get(lang, lang)
        print(f"    • {lang_name:<16}: {metrics['tokens_per_word_fertility']:<5} tokens/word | {metrics['roundtrip_accuracy_pct']}% exact roundtrip | {metrics['token_count']} tokens ({metrics['word_count']} words)")

    # Test special token IDs and language conditioning
    print("\n  Testing Special Token Recognition & Routing:")
    for st in DEFAULT_SPECIAL_TOKENS:
        tid = tokenizer.token_to_id(st)
        print(f"    {st:<8} -> Token ID {tid}")

    # Test encoded sentence with language prefix
    sample = "الصابة متاع الزيتون السنة برشا باهية"
    encoded_ids = tokenizer.encode(sample, add_special_tokens=True, lang="tn")
    decoded_sample = tokenizer.decode(encoded_ids)
    print(f"\n  Conditioned Encoding Test (Tunisian Derja):")
    print(f"    Input:    '{sample}'")
    print(f"    Encoded:  {encoded_ids}")
    print(f"    Decoded:  '{decoded_sample}'")

    # Save evaluation report
    eval_path = Path("data/evaluation/tokenizer_evaluation.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    print(f"\n  ✓ Saved evaluation report to {eval_path}")

    print("\n" + "=" * 60)
    print("  Tokenizer Training & Evaluation Complete ✓")
    print("=" * 60)

    return tokenizer, eval_results


if __name__ == "__main__":
    train_and_evaluate_tokenizer()
