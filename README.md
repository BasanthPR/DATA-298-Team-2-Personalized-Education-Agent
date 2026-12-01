# Professor in a Box: CS Tutoring with Fine-Tuned LLMs and RAG

Professor in a Box helps students work through computer science topics using their own study materials. The app builds a learning path, generates quizzes, and answers questions with passages retrieved from uploaded documents. We used fine-tuning to adapt how a model teaches and retrieval-augmented generation (RAG) to supply the material it should teach from. Those are separate parts of the system and have separate evaluations.

This was a Spring 2026 San José State University MS Data Analytics capstone. Basanth Periyapatna Roopa Kumar worked on the backend, model inference, and deployment. [Final report](docs/Final_Report.pdf) · [Poster](docs/Poster.pdf) · [Portfolio write-up](https://basanthyajman.com/publication/personalized-education-agent)

## A tutoring request from upload to answer

1. **Sign in and choose a topic.** The React app supports learning paths, milestone quizzes, a React Flow concept map, chat history, and voice input and playback through browser speech APIs. Express handles the REST routes. Prisma and SQLite persist users, paths, milestones, and chat records. Accounts use bcrypt password hashes and signed JWTs.
2. **Upload a study document.** The authenticated upload route accepts a multipart file through Multer, sends it to LlamaParse on LlamaCloud, polls for completion, and returns Markdown. Vector indexing is asynchronous, so a successful parse can return before the document is searchable.
3. **Build and query the vector index.** The checked-in service splits Markdown at newline or sentence boundaries with an 800-character target and no configured overlap. Gemini `text-embedding-004` embeds the chunks and the query. ChromaDB stores chunks in a collection per account with filename and chunk metadata. The RAG routes request up to five results and assemble the returned text into context.
4. **Generate and stream.** The app can select a Modal-hosted adapter or a cloud provider. Modal streams server-sent events to Express, which forwards text chunks to the browser. Batch requests can return structured JSON. The cloud prompt asks for citations from the retrieved text. The current service flattens retrieved chunks into text, so citation and page-level attribution need separate verification. If retrieval returns no context, the streaming prompt permits general-knowledge answers.
5. **Handle upstream failures.** Batch generation can fall through OpenAI, DeepSeek, and Gemini on recognized quota or credential errors. Streaming RAG has its own routing: the current fine-tuned timeout handler sends a warmup message. Cloud OpenAI or DeepSeek streams can switch to Gemini for recognized quota or credential errors. The JSON RAG route maps fine-tuned selections to OpenAI before calling the batch generator. These are code paths. They do not establish measured availability.

## Training data and model development

The [EDA notebooks](EDA/) explore APPS, Codeforces, LeetCode, and a CS question-answer collection. The [processing notebooks](Data%20Processing/) build examples from LeetCode and programming-book data. The [Airflow DAGs](ETL/dags/) show Hugging Face dataset streaming, CSV staging, Amazon S3 transfer via `S3Hook`, and pandas cleaning in an Astronomer environment. Some dataset identifiers are placeholders or repeated examples. The DAGs illustrate orchestration and are separate from the dataset assembly run captured in each training notebook.

| Artifact | Model and workflow |
| --- | --- |
| [DATA 298A fine-tuning and model evaluation](DATA_298A_Project_Finetuning_Model_Evals.ipynb) | Qwen2.5-Coder-7B-Instruct base model compared with CS supervised fine-tuning and tutor LoRA adapters. Includes Cosmopedia data preparation, text similarity, perplexity, code tests, and a small model-as-judge rubric. |
| [Saved Mistral training run](Mistral_Finetuning_3b_FIXED.ipynb) | The actual model ID in this run is Mistral-7B-Instruct-v0.3. It streams and filters Cosmopedia, retaining 5,000 CS examples in the saved run, then uses a held-out split, Transformers/TRL, PEFT LoRA, and 4-bit NF4 quantization with bitsandbytes. The configured rank is 16, alpha 32, dropout 0.05, sequence length 1,024, and effective batch size 16. The notebook tracks training and evaluation loss. |
| [Ministral 3 experiment](Ministral3_CS_Education_Agent_FineTuning.ipynb) | Configurable 3B or 8B training recipe with 4-bit QLoRA and a base-versus-adapter evaluation suite. The notebook is checked in without saved execution results. It defines ROUGE, BLEU, BERTScore, perplexity, MMLU-CS, HumanEval Pass@1, and generation latency distributions including P50, P95, P99, mean, and standard deviation. |
| [Modal inference registry](modal_server.py) | Loads Mistral-7B-Instruct-v0.3 and DeepSeek-R1-Distill-Qwen-7B with Hugging Face PEFT adapters. The [adapter publishing script](push_adapters.py) and [notebook](push_adapters.ipynb) capture publishing steps. |

## Evaluation

### Application-level evaluation in the capstone report

| Configuration | RAGAS faithfulness | Hallucination rate | Mean time to first token |
| --- | ---: | ---: | ---: |
| Zero-shot baseline | 0.42 | 15.4% | 1,200 ms |
| Vanilla RAG | 0.88 | 4.2% | 750 ms |
| Agentic RAG | 0.94 | <2.0% | 680 ms |

The report also defines answer relevancy and context recall. It records a 22% academic-table retrieval failure rate for the earlier PyPDF2 parser and a 12% context-recall lift after changing chunking. Its vector analysis covers 4,520 chunks, a mean length of 742 characters, embedding sparsity below 0.05%, and mean cosine similarity of 0.82 within topics versus 0.34 across topics. It also records 94% prerequisite-gap diagnostic accuracy, 98% missing-information identification, 99.9% uptime during stress tests, and an example of 12.4 seconds to ingest a 1,000-page textbook. These are historical report measurements. The repository does not bundle the raw RAGAS traces, test set, or stress-test harness needed to reproduce them on this commit. [Final report, Sections 3, 4, and 6](docs/Final_Report.pdf)

The report compares candidate models with MMLU Biology and Computer Science, HellaSwag, Winogrande, ARC-Challenge, perplexity, and tokens per second. Its DeepSeek-R1 7B row lists 68% on MMLU Biology, 81% on HellaSwag, 76% on Winogrande, and 3.4 tokens per second. Those candidate-model measurements and the current provider settings describe different parts of the project. [Final report, Section 4.3](docs/Final_Report.pdf)

### Saved Mistral-7B notebook run

| Metric | Base | Fine-tuned |
| --- | ---: | ---: |
| ROUGE-1 | 0.1605 | 0.2745 |
| ROUGE-L | 0.0755 | 0.1124 |
| BLEU-4 | 0.0039 | 0.0101 |
| BERTScore precision / recall / F1 | 0.7231 / 0.7139 / 0.7183 | 0.7928 / 0.7592 / 0.7753 |
| Perplexity | 8.0908 | 2.5019 |
| MMLU-CS overall, 120 questions | 39.17% | 19.17% |
| College CS / high school CS / computer security | 30.0% / 37.5% / 50.0% | 20.0% / 20.0% / 17.5% |
| HumanEval Pass@1 | 0.0% | 0.0% |
| Full-generation latency P50 / P95 / mean | 9,663 / 9,731 / 9,658 ms | 13,948 / 14,034 / 13,950 ms |

The adapter improved similarity to reference answers and reduced perplexity in this run. It also scored lower on MMLU-CS, showed no HumanEval gain, and missed the notebook's 200 ms P50 target. Full-generation latency includes the model producing its answer, while the report's time to first token stops when the response begins. [Saved Mistral notebook](Mistral_Finetuning_3b_FIXED.ipynb)

The separate Qwen experiment records perplexity of **4.235 / 3.879 / 3.715** for the base, CS-SFT, and tutor variants. In that same order, normalized BLEU was **0.1184 / 0.1413 / 0.1346**, ROUGE-L **0.2649 / 0.3159 / 0.2981**, BERTScore F1 **0.8670 / 0.8814 / 0.8841**, and Pass@1 on its ten custom code exercises **90% / 90% / 100%**. The small model-judged comparison scored correctness, clarity, and pedagogy on a 1-to-5 rubric and recorded pairwise wins and ties. These custom tasks and judgments are separate from HumanEval. [Qwen evaluation notebook](DATA_298A_Project_Finetuning_Model_Evals.ipynb)

## Stack and deployment

| Layer | Implementation |
| --- | --- |
| Web client | React 19, Vite 7, React Router, React Flow, Mermaid, React Markdown and GFM, CSS, Web Speech API |
| API and state | Node.js 20, Express 5, Prisma 5, SQLite, bcrypt, JWT, Multer |
| Retrieval | LlamaCloud/LlamaParse, Google Generative AI SDK, Gemini embeddings, ChromaDB |
| Training and inference | Python, PyTorch, Transformers, TRL, PEFT, bitsandbytes, Hugging Face Hub, Modal and FastAPI |
| Data preparation and evaluation | Airflow, Astronomer, S3, Hugging Face Datasets, pandas, NumPy, Matplotlib, Hugging Face Evaluate |
| Infrastructure | Render Blueprint and Docker, optional GitHub Pages build workflow, AWS EC2 and CloudWatch inference variant |

The [Render Blueprint](render.yaml) configures a Vite static site and a Docker API backed by a persistent SQLite disk. The [Pages workflow](.github/workflows/deploy-frontend.yml) is a separate static deployment path. The [Modal server](modal_server.py) configures an NVIDIA A10G, a persistent Hugging Face weight cache, and scale-to-zero with a 60-second idle window. It eagerly loads DeepSeek and loads Mistral on demand. That saves idle GPU time and makes cold starts visible to the API and user. [EC2 variant](server.py) · [Inference smoke script](test_api.sh)

The implementation logs requests, retrieval progress, provider failures, and Modal batch latency. Run-specific logs, costs, latency percentiles, citation accuracy, and usage or learning outcomes would need to be measured separately for a deployed version. Use disposable documents for a local demo. The repository's upload flow keeps a local copy and sends the file to an external parsing provider.

## Run the web app locally

Use Node.js 20 and npm. From the repo root, run the API and the web client in separate terminals.

```bash
cd Backend
npm ci
export DATABASE_URL="file:./dev.db"
export JWT_SECRET="$(openssl rand -hex 32)"
npx prisma migrate deploy
npm start
```

```bash
cd Frontend
npm ci
npm run dev
```

Vite proxies `/api` to port 4000 by default. Signup, login, and persistence can be exercised with the API and SQLite alone. For document retrieval, run a separate ChromaDB server on port 8000 or set `CHROMA_URL` in the backend. Configure the backend with parsing, embedding, and generation credentials and, when using Modal, the appropriate inference endpoint URLs. Keep provider secrets server-side. The [backend environment example](Backend/.env.example), [Render manifest](render.yaml), and [Docker startup files](Backend) show the service settings.

| API area | Entry points |
| --- | --- |
| Account | `POST /api/auth/signup`, `POST /api/auth/login` |
| Documents and RAG | `POST /api/uploads/document`, `POST /api/ai/ask-rag`, `POST /api/ai/stream-rag` |
| Generation | `POST /api/ai/generate`, `POST /api/ai/stream-generate` |
| Learning paths and chats | `/api/paths`, `/api/chats` |

A local check built the Vite bundle and passed signup, login, and authenticated path listing. The Prisma migration CLI returned a schema-engine error on that macOS run. To reproduce the same smoke check if you hit that error, initialize a fresh disposable database from the checked-in SQL before starting the API.

```bash
demo_dir="$(mktemp -d)"
export DATABASE_URL="file:$demo_dir/piab.db"
sqlite3 "$demo_dir/piab.db" < prisma/migrations/20260503202714_init/migration.sql
npm start
```

That check covers the browser build and local API state. Cloud inference, document indexing, and the report benchmarks require their own environments.

## Team

Basanth Periyapatna Roopa Kumar, Manav Rajesh Anandani, Nandhakumar Apparsamy, Nischitha Nagendran, and Nitya Rondla. San José State University, DATA 298B, Spring 2026.
