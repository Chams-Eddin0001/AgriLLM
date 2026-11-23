"""Tests for the trainer, evaluation metrics and generator."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils.data import DataLoader

from agrillm.config import AgriLLMConfig, ModelConfig
from agrillm.data.dataset import AgriDataset, agri_collate_fn
from agrillm.evaluation.metrics import evaluate_model
from agrillm.inference.generator import AgriGenerator
from agrillm.model.language_model import AgriLLMModel
from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer
from agrillm.training.trainer import Trainer, make_lr_lambda

TEXTS = {
    "en": "The olive fruit fly lays eggs under the skin of the fruit and lowers oil quality.",
    "fr": "La mouche de l'olive pond ses oeufs sous la peau du fruit et réduit la qualité de l'huile.",
    "ar": "تضع ذبابة الزيتون بيوضها تحت قشرة الثمرة مما يخفض جودة الزيت.",
    "tn": "الصابة متاع الزيتون السنة برشا باهية والفلاح لازم يراقب الذبابة.",
}


@pytest.fixture(scope="module")
def tokenizer():
    tok = AgriTokenizer(vocab_size=320)
    tok.train_from_iterator(list(TEXTS.values()) * 5, vocab_size=320, min_frequency=1)
    return tok


@pytest.fixture()
def records():
    recs = []
    for i in range(3):
        for lang, text in TEXTS.items():
            recs.append({"doc_id": f"{lang}-{i}", "language": lang, "text": text})
    return recs


def _loader(records, tokenizer, shuffle=False):
    ds = AgriDataset(records, tokenizer, max_seq_length=16)
    return DataLoader(ds, batch_size=4, shuffle=shuffle, collate_fn=agri_collate_fn)


def _config(tokenizer, tmp_path, **train_overrides):
    cfg = AgriLLMConfig(
        model=ModelConfig(
            vocab_size=tokenizer.get_vocab_size(),
            context_length=16,
            embed_dim=32,
            num_heads=2,
            num_layers=2,
            ff_dim=64,
            dropout=0.0,
        )
    )
    t = cfg.training
    t.learning_rate = 3e-3
    t.max_epochs = 25
    t.warmup_steps = 2
    t.log_every_n_steps = 1
    t.eval_every_n_steps = 5
    t.save_every_n_steps = 5
    t.checkpoint_dir = str(tmp_path / "ckpt")
    t.log_dir = str(tmp_path / "logs")
    for k, v in train_overrides.items():
        setattr(t, k, v)
    return cfg


def test_lr_schedule_warmup_and_decay():
    fn = make_lr_lambda(warmup_steps=10, total_steps=100, kind="cosine", min_ratio=0.1)
    warm = [fn(s) for s in range(10)]
    assert warm == sorted(warm) and warm[-1] == pytest.approx(1.0)
    assert fn(10) == pytest.approx(1.0)
    assert fn(100) == pytest.approx(0.1)
    assert all(0.1 - 1e-9 <= fn(s) <= 1.0 + 1e-9 for s in range(0, 101))


def test_evaluate_model_reports_per_language(tokenizer, records, tmp_path):
    cfg = _config(tokenizer, tmp_path)
    model = AgriLLMModel(cfg.model)
    res = evaluate_model(model, _loader(records, tokenizer))
    assert set(res["per_language"]) == {"en", "fr", "ar", "tn"}
    assert res["tokens"] > 0
    # Untrained model should be near uniform: loss ~ ln(vocab)
    assert abs(res["loss"] - math.log(cfg.model.vocab_size)) < 1.0


def test_trainer_reduces_loss_and_saves_checkpoints(tokenizer, records, tmp_path):
    cfg = _config(tokenizer, tmp_path)
    model = AgriLLMModel(cfg.model)
    train_loader = _loader(records, tokenizer, shuffle=True)
    val_loader = _loader(records, tokenizer)

    before = evaluate_model(model, val_loader)["loss"]
    summary = Trainer(model, train_loader, val_loader, cfg, run_name="t").train()
    after = evaluate_model(model, val_loader)["loss"]

    assert after < before - 0.5, f"loss did not drop enough: {before} -> {after}"
    assert summary["steps"] > 0
    run_dir = tmp_path / "ckpt" / "t"
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "best.pt").exists()
    assert (tmp_path / "logs" / "t.jsonl").exists()
    # keep_last_n_checkpoints (default 3) is enforced
    assert len(list(run_dir.glob("step_*.pt"))) <= 3


def test_resume_restores_step(tokenizer, records, tmp_path):
    cfg = _config(tokenizer, tmp_path, max_epochs=2)
    model = AgriLLMModel(cfg.model)
    loader = _loader(records, tokenizer)
    t1 = Trainer(model, loader, loader, cfg, run_name="r")
    t1.train()

    t2 = Trainer(AgriLLMModel(cfg.model), loader, loader, cfg, run_name="r2")
    t2.load_checkpoint(tmp_path / "ckpt" / "r" / "last.pt")
    assert t2.step == t1.step


def test_generator_from_checkpoint(tokenizer, records, tmp_path):
    cfg = _config(tokenizer, tmp_path, max_epochs=3)
    model = AgriLLMModel(cfg.model)
    loader = _loader(records, tokenizer)
    Trainer(model, loader, loader, cfg, run_name="g").train()

    tok_dir = tmp_path / "tok"
    tokenizer.save(tok_dir)
    gen = AgriGenerator.from_checkpoint(tmp_path / "ckpt" / "g" / "last.pt", tok_dir)

    a = gen.generate("The olive", lang="en", max_new_tokens=8, seed=1)
    b = gen.generate("The olive", lang="en", max_new_tokens=8, seed=1)
    assert a == b
    assert a["new_tokens"] <= 8
    assert isinstance(a["text"], str)

    greedy = gen.generate("La mouche", lang="fr", max_new_tokens=5, temperature=0.0)
    assert greedy["new_tokens"] <= 5

    with pytest.raises(ValueError):
        gen.generate("x", lang="xx")


def test_early_stopping_triggers(tokenizer, records, tmp_path, monkeypatch):
    cfg = _config(tokenizer, tmp_path, max_epochs=20, eval_every_n_steps=1, early_stopping_patience=2)
    model = AgriLLMModel(cfg.model)
    loader = _loader(records, tokenizer)

    eval_call_count = 0

    def mock_eval(*args, **kwargs):
        nonlocal eval_call_count
        eval_call_count += 1
        return {"loss": 5.0 + eval_call_count * 0.1, "perplexity": 100.0, "per_language": {}, "tokens": 100}

    monkeypatch.setattr("agrillm.training.trainer.evaluate_model", mock_eval)

    trainer = Trainer(model, loader, loader, cfg, run_name="es")
    summary = trainer.train()

    assert summary["early_stopped"] is True
    # Initial eval at step 1 sets best_val_loss, then 2 non-improving evals (steps 2 and 3) trigger early stop
    assert summary["steps"] == 3
    assert trainer.early_stopped is True


def test_generator_never_emits_special_tokens(tokenizer, tmp_path):
    cfg = _config(tokenizer, tmp_path)
    model = AgriLLMModel(cfg.model)
    gen = AgriGenerator(model, tokenizer)
    out = gen.generate("The", lang="en", max_new_tokens=20, seed=3)
    for tag in ("<pad>", "<unk>", "<bos>", "<ar>", "<tn>", "<fr>", "<en>", "<crop>"):
        assert tag not in out["text"]
