# Batching Scheduler

A highly extendable Python batching scheduler for machine learning inference, inspired by vLLM server mechanics.

## Overview

This project provides a production-ready batching scheduler system designed for efficient ML model inference. It features a modular architecture, a pluggable scheduler system, and deep integration with Hugging Face Transformers.

## Features

- **vLLM-Compatible Server**: FastAPI-based server with OpenAI-compatible endpoints.
- **Extensible Scheduler System**: Easily add new scheduling algorithms.
- **Hugging Face Integration**: Load and serve any model from the Hugging Face Hub.
- **High Performance**: Asynchronous processing, dynamic batching, and performance optimizations.
- **Production-Ready**: Comes with configuration management, structured logging, metrics, and health checks.

## Getting Started

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/batching-scheduler.git
   cd batching-scheduler
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Server

```bash
python -m batching_scheduler.server \
  --scheduler naive \
  --model-name microsoft/DialoGPT-medium \
  --max-batch-size 32 \
  --batch-timeout 100
```

## Architecture

(Documentation to be added)

## Usage

(Documentation to be added)

