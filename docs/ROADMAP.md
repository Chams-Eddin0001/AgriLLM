# AgriLLM Roadmap

## Done
- [x] Config, normalizer, corpus pipeline (license check, dedup, doc-level splits)
- [x] Byte-level BPE tokenizer (ar / tn / fr / en + language tags)
- [x] Decoder-only Transformer + tests
- [x] Training loop (`scripts/train.py`, `agrillm.training.Trainer`)
- [x] Evaluation: loss / perplexity, per language (`agrillm.evaluation`)
- [x] Generation + HTTP API (`agrillm.inference`, `docs/AGRICONNECT_INTEGRATION.md`)
- [x] Real-data ingestion with a provenance manifest (`scripts/ingest_real_data.py`)

## Blocking quality (needs you, not code)
1. **Real data.** Target: at least a few million tokens across ar / tn / fr / en, with true
   source URL + license per document. Start with sources that are clearly open
   (FAO publications, AGROVOC, HAL/INRAE open papers, Wikipedia agri articles, open Derja corpora).
   Send permission requests for INRAT / IRESA / ONAGRI (see `HUMAN_TASKS.md`).
2. **Expert review** of anything that mentions dosages, PHI, NPK rates.
3. **Derja terms** validated by native farmers/agronomists.

## Next engineering steps (after data)
- [ ] Retrain tokenizer on the real corpus, then train the research config; track val perplexity per language
- [ ] Q&A / instruction dataset (question, answer, language, crop) written or reviewed by an agronomist
- [ ] Supervised fine-tuning on the Q&A set so the model answers instead of just continuing text
- [ ] Safety layer: refuse or add "ask an engineer" for dosage questions
- [ ] Optional: retrieval (RAG) over the licensed documents so answers cite their source
- [ ] Optional: plant-disease image classifier for AgriConnect listings/community photos

## Honest expectation
A from-scratch model of ~7M parameters trained on a small corpus will be fluent only on text
close to its training data. For production-grade answers inside AgriConnect, plan to combine
it with retrieval over verified documents, or move to fine-tuning a pretrained multilingual model.
