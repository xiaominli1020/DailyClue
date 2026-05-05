#!/bin/bash
# ------------------------------------------------------------------
# Seek-and-Solve: DailyClue Benchmark - Quick Start Demo Script
# ------------------------------------------------------------------

echo "🚀 Starting DailyClue Quick Demo..."

# 1. Check/Install dependencies
echo -e "\n📦 Step 1: Checking dependencies..."
pip install -r requirements.txt

# 2. Download Dataset
echo -e "\n📥 Step 2: Downloading dataset from Hugging Face..."
huggingface-cli download --repo-type dataset Crysun/DailyClue --local-dir dataset

# 3. Check for API keys
if [ -z "$OPENAI_API_KEY" ]; then
    echo -e "\n⚠️ Warning: OPENAI_API_KEY is not set."
    echo "Please set it before running. Example:"
    echo "export OPENAI_API_KEY='your-key'"
    exit 1
fi

# 4. Run Inference
# Using gpt-4o-mini as a fast, cheap model for the demo
echo -e "\n🧠 Step 3: Running Inference with gpt-4o-mini..."
python infer/inference.py \
    --dataset ./dataset \
    --model_names "gpt-4o-mini" \
    --prompt_mode "b"

# 5. Run Evaluation
echo -e "\n📊 Step 4: Running Evaluation..."
# The inference script will output: response_gpt-4o-mini_mode_b.jsonl
python eval/eval.py \
    --predicted_file response_gpt-4o-mini_mode_b.jsonl \
    --model_name "gpt-4o-mini"

# 6. Generate Leaderboard
echo -e "\n🏆 Step 5: Generating Leaderboard..."
python tools/generate_leaderboard.py --dir .

echo -e "\n✅ Demo completed successfully! Check the output JSONL files for detailed results."
