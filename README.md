## ECE495 Final Project — Retrieval-Augmented QA on WikiQA

This project implements a simple Retrieval-Augmented Generation (RAG) pipeline on the Microsoft Research WikiQA dataset. It uses BERT to embed candidate sentences, FAISS for nearest-neighbor retrieval, and a generative model (GPT-2 or GPT‑Neo) to compose answers with retrieved context. Everything is contained in the notebook `FinalProject.ipynb`.

### Project Structure

- `FinalProject.ipynb`: end-to-end pipeline
  - Load WikiQA data
  - Build BERT sentence embeddings and a FAISS index
  - Retrieve top‑k sentences for a user question
  - Generate answers with GPT‑2 or GPT‑Neo (two variants in the notebook)
- `WikiQACorpus/`: dataset and evaluation assets from Microsoft Research
  - `WikiQA-*.tsv`, `*.txt`, `*.ref`: dataset splits and references
  - `emnlp-table/*.rank`: example ranking outputs from the EMNLP paper
  - `eval.py`: official Answer Triggering evaluation script
- `ECE495_Final_Project.pdf`, `Project Proposal 495.pdf`: report and proposal

### Requirements

- Python 3.10+ (tested on macOS; CPU is fine, GPU optional)
- Packages:
  - core: `numpy pandas nltk scikit-learn torch tqdm`
  - models: `transformers datasets sentencepiece`
  - retrieval: `faiss-cpu` (or `faiss-gpu` if you have CUDA)

Install (CPU-only):

```bash
pip install numpy pandas nltk scikit-learn torch tqdm \
    transformers datasets sentencepiece faiss-cpu
```

Optional (GPU FAISS via conda):

```bash
conda install -c pytorch -c nvidia faiss-gpu
```

### Quickstart (Notebook)

1) Open `FinalProject.ipynb` and run all cells. The notebook will:
- Read `WikiQACorpus/WikiQA-*.tsv` and keep `Question`, `Sentence`, `Label`
- Encode ~26k unique sentences with `bert-base-uncased`
- Build a FAISS index and expose a `retrieve(question, k)` function
- Load a generator (GPT‑2 or GPT‑Neo) and expose a `generate_answer_*` function

2) Ask a question (inside the notebook):

```python
user_question = "How are glacier caves formed?"
retrieved = retrieve(user_question, k=10)
answer = generate_answer_with_rag(user_question, retrieved_docs=retrieved)
print(answer)
```

Notes:
- On CPU, BERT encoding of the full corpus takes a few minutes. Subsequent queries are fast.
- GPT‑Neo 2.7B is large; if memory is limited, use GPT‑2 or a smaller Neo checkpoint (e.g., `EleutherAI/gpt-neo-125M`).

### Evaluation (Answer Triggering)

The dataset includes the official script for the Answer Triggering task. You can run it on the provided EMNLP baseline ranking files:

```bash
python WikiQACorpus/eval.py \
  WikiQACorpus/WikiQA-test.ref \
  WikiQACorpus/emnlp-table/WikiQA.CNN-Cnt.test.rank
```

The current notebook demonstrates RAG-style answer generation and does not export TREC-style ranking files by default. If you want to evaluate your own retrieval scores with `eval.py`, add an export step to write a rank file matching the expected format and pass it as the second argument to `eval.py`.

### Design Overview

- Retrieval: BERT mean-pooled embeddings over token representations, indexed with FAISS (L2). Queries are encoded the same way and searched via top‑k.
- Generation: A prompt is built from the retrieved sentences and fed to a causal LM (GPT‑2 or GPT‑Neo) to produce an answer.
- Goal: Illustrate a minimal RAG pipeline over WikiQA rather than train a supervised answer selection model.

### Troubleshooting

- GPT‑2 pad/eos warning: set the pad token and pass an attention mask when generating.

```python
gpt_tokenizer.pad_token = gpt_tokenizer.eos_token
outputs = gpt_model.generate(
    inputs,
    pad_token_id=gpt_tokenizer.eos_token_id,
    # also pass attention_mask from the tokenizer call
)
```

- FAISS install on macOS/ARM: prefer `faiss-cpu` via pip; GPU builds require conda + CUDA on Linux.
- OOM with GPT‑Neo 2.7B: switch to GPT‑2 or `EleutherAI/gpt-neo-125M`.

### Dataset License and Citation

This project uses the Microsoft Research WikiQA corpus. Please review `WikiQACorpus/LICENSE.pdf` and cite the dataset:

Yang, Yi; Yih, Wen-tau; Meek, Christopher. WikiQA: A Challenge Dataset for Open-Domain Question Answering. In Proceedings of EMNLP 2015.

BibTeX (from `WikiQACorpus/README.txt`):

```
@InProceedings{YangYihMeek:EMNLP2015:WikiQA,
  author    = {Yang, Yi  and  Yih, Wen-tau  and  Meek, Christopher},
  title     = {{WikiQA}: {A} Challenge Dataset for Open-Domain Question Answering},
  booktitle = {Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  month     = {September},
  year      = {2015},
  address   = {Lisbon, Portugal},
  publisher = {Association for Computational Linguistics}
}
```

### Acknowledgments

- Microsoft Research for WikiQA and evaluation code
- Hugging Face Transformers for `bert-base-uncased`, GPT‑2, and GPT‑Neo models
- Facebook AI Research for FAISS


