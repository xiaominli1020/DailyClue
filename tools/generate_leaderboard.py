#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import glob
import argparse

def safe_division(numerator, denominator):
    return (numerator / denominator) * 100.0 if denominator else 0.0

def generate_leaderboard(directory):
    # Find all eval_result_*.jsonl files
    eval_files = glob.glob(os.path.join(directory, "eval_result_*.jsonl"))
    
    if not eval_files:
        print(f"No eval_result_*.jsonl files found in '{directory}'.")
        print("Please run eval/eval.py first to generate evaluation results.")
        return

    # Categories to display
    categories = [
        "location identification",
        "spatial reasoning",
        "daily commonsense reasoning",
        "science"
    ]
    
    header_mapping = {
        "location identification": "Location",
        "spatial reasoning": "Spatial",
        "daily commonsense reasoning": "Daily Commonsense",
        "science": "Scientific"
    }

    results = []

    for file_path in eval_files:
        filename = os.path.basename(file_path)
        # Extract model name from filename: eval_result_response_gpt-4o_mode_b.jsonl
        model_name = filename.replace("eval_result_", "").replace("response_", "").replace(".jsonl", "")
        
        counters = {cat: {"correct": 0, "total": 0} for cat in categories}
        overall = {"correct": 0, "total": 0}

        try:
            with open(file_path, "r", encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        cat = record.get("category_1", "").lower()
                        is_correct = record.get("is_correct", False)
                        
                        if cat in counters:
                            counters[cat]["total"] += 1
                            overall["total"] += 1
                            if is_correct:
                                counters[cat]["correct"] += 1
                                overall["correct"] += 1
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue
            
        if overall["total"] == 0:
            continue
            
        model_result = {
            "model": model_name,
            "overall": safe_division(overall["correct"], overall["total"]),
        }
        for cat in categories:
            model_result[cat] = safe_division(counters[cat]["correct"], counters[cat]["total"])
            
        results.append(model_result)

    if not results:
        print("No valid evaluation data found in the files.")
        return

    # Sort results by overall score descending
    results.sort(key=lambda x: x["overall"], reverse=True)

    # Print markdown table
    print("\n### 🏆 Auto-Generated Leaderboard\n")
    headers = ["Model", "Overall"] + [header_mapping[cat] for cat in categories]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "|" + "|".join(["---"] * len(headers)) + "|"
    
    print(header_line)
    print(sep_line)
    
    for res in results:
        row = [res["model"], f"{res['overall']:.2f}"]
        for cat in categories:
            row.append(f"{res[cat]:.2f}")
        print("| " + " | ".join(row) + " |")
        
    print("\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a Markdown leaderboard from DailyClue evaluation results.")
    parser.add_argument("--dir", type=str, default=".", help="Directory containing eval_result_*.jsonl files (default: current dir).")
    args = parser.parse_args()
    
    generate_leaderboard(args.dir)
