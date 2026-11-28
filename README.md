# NVIDIA Labs

**Exploring the NVIDIA Accelerated Computing & AI Ecosystem**

NVIDIA Labs is a hands-on collection of experiments exploring NVIDIA's GPU computing, AI, inference, training, data, and agent technologies. Each lab is designed to be a focused, reproducible experiment using GPU sandboxes and NVIDIA tools, with notes, measurements, and lessons learned along the way.

The project is intended as a practical learning and portfolio repository—not a single application. Experiments will be added incrementally as environments and resources become available.

🚧 WORK IN PROGRESS 🚧

If a lab name is clickable, I've started experimenting with it and committed some code.

Lab 08 — AI Agents is particularly relevant to my work. I'm an AI Engineer at a large enterprise, supporting our in-house LangSmith clusters on Azure and exploring NVIDIA NeMo Relay hands-on as I evaluate its capabilities for our AI infrastructure.

## Labs

| # | Lab | Technologies | Focus |
|---|---|---|---|
| 01 | [CUDA](labs/cuda) | CUDA, CUDA Python, CUDA Rust | GPU computation, kernels, memory, and programming experiments |
| 02 | LLM Inference | TensorRT-LLM | Optimize and measure LLM inference performance |
| 03 | Model Serving | Triton Inference Server | Deploy and serve models through inference APIs |
| 04 | NVIDIA NIM | NVIDIA NIM | Explore deployable inference microservices |
| 05 | Model Training | NeMo | Training and fine-tuning experiments |
| 06 | Distributed Training | Megatron-LM | Explore tensor and pipeline parallelism |
| 07 | RAG | NeMo Retriever, NVIDIA Ingest | Document ingestion and retrieval workflows |
| 08 | AI Agents | NeMo Agent Toolkit | Agent workflows, evaluation, and tooling |
| 09 | Simulation & Robotics | Isaac Sim | Simulation and robotics experiments |
| 10 | GPU Observability | DCGM, Nsight | GPU telemetry, profiling, and performance analysis |
| 11 | AI Blueprints | NVIDIA AI Blueprints | Explore end-to-end reference AI workflows |
| 12 | GPU Data Analytics | RAPIDS | GPU-accelerated data processing and analytics |

## Lab format

Each experiment aims to document:

- **Objective:** What is being explored?
- **Environment:** Launchable, GPU, and software configuration.
- **Experiment:** Steps, code, and workload.
- **Measurements:** Performance, resource usage, or other relevant results.
- **Observations:** Findings, limitations, and lessons learned.
- **Cleanup:** How to stop or remove resources.

## Repository structure

```text
nvidialab/
├── labs/
├── benchmarks/
├── architecture/
├── notes/
└── launchables/
```

Labs and experiments will evolve over time. Hardware requirements, availability, and licensing vary by technology.
