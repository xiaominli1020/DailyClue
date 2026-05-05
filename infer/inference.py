#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import base64
from io import BytesIO
from PIL import Image
from openai import OpenAI
import re
import time
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

openai_api_key = os.environ.get("OPENAI_API_KEY", "")
openai_api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")


def get_chat_template():
    return """
Below are some examples of how to response to the user's question.
"""


def get_gpt4_score_ICE():
    """
    Few-shot examples for Location Identification (Mode C).
    Each example follows a Clue-first → Reasoning → Answer structure.
    """
    example_1 = """<think><image clue>1: The text on the sign "Etn..." or "Edo". <image clue>2: The pedestrian traffic sign. <image clue>3: The blue glass corner-cut design of the Titanium La Portada building. <image clue>4: Wide streets and bus lanes. 
Based on the visual clues, Clue 3 identifies the Titanium La Portada building, which is a landmark in the 'El Golf'/'Sanhattan' area of the Santiago financial district. Clue 4 suggests this is likely Avenida Apoquindo. Although the text in Clue 1 is not perfectly clear, the combination of the unique building architecture and the street layout strongly points to Santiago. Previously, the user predicted locations in the Santiago Metropolitan Region. Therefore, this picture shows an area in this region.</think> <answer>$Chile,Santiago Metropolitan Region$</answer>"""

    example_2 = """<think><image clue>1: The sandstone temple complex. <image clue>2: The rock-cut stela. <image clue>3: The desert sand environment. <image clue>4: Hieroglyphic carvings. 
The visual clues show a sandstone temple with hieroglyphics and a rock-cut stela (Clues 1, 2, 4) located in a desert environment (Clue 3). These features are characteristic of the Abu Simbel temples. The location is near Lake Nasser, which is in the Aswan Governorate of Egypt.</think> <answer>$Egypt,Aswan Governorate$</answer>"""

    example_3 = """<think><image clue>1: The Atatürk Cultural Center (modern rectangular building). <image clue>2: The white flagpoles. <image clue>3: The tram line above the street. <image clue>4: Gray brick paved ground. 
Starting with the clues, the modern building in Clue 1 resembles the Atatürk Cultural Center. The presence of the tram line (Clue 3) and the specific paving (Clue 4) matches the humanistic characteristics of Taksim Square. The white flagpoles (Clue 2) are also consistent with this location. On the right are modern apartments, left are older buildings, conforming to the square's layout.</think> <answer>$Turkey,Istanbul$</answer>"""

    return [example_1, example_2, example_3]


def clean_few_shot_example(example: str, mode: str) -> str:
    """
    Strip or reshape a few-shot example to match the target prompt mode.

    Mode A: remove the entire <think>...</think> block (direct answer only).
    Mode B: keep the reasoning text but remove <image clue> annotations.
    Mode C: return the example unchanged.
    """
    if mode == "a":
        cleaned = re.sub(r"<think>.*?</think>\s*", "", example, flags=re.DOTALL)
        return cleaned.strip()

    elif mode == "b":
        match = re.search(r"(<think>)(.*?)(</think>)", example, re.DOTALL)
        if match:
            start_tag, content, end_tag = match.groups()
            content_clean = re.sub(r"<image clue>.*?(?=(\n|Based on|Starting with|The visual clues))", "", content,
                                   flags=re.DOTALL)
            content_clean = re.sub(r"<image clue>\d+:.*?(?=(\.|$))", "", content_clean, flags=re.DOTALL)
            return f"{start_tag}{content_clean.strip()}{end_tag} {example.split('</think>')[-1]}"
        return example

    else:
        return example


def get_prompt(mode: str = "c"):
    raw_examples = get_gpt4_score_ICE()
    cleaned_examples = [clean_few_shot_example(ex, mode) for ex in raw_examples]

    demo_prompt = get_chat_template()
    for example in cleaned_examples:
        demo_prompt += example + '\n\n'
    return demo_prompt


def get_system_prompt(category: str, format_type: str, mode: str) -> str:
    """Build the system prompt based on question category, answer format, and prompt mode."""
    category = category.lower()
    format_type = format_type.lower() if format_type else ""

    base_role = "You are an expert AI assistant with advanced visual reasoning capabilities."
    strict_format_suffix = "CRITICAL: You MUST MUST output the final answer wrapped in <answer>...</answer> tags at the very end. Ensure the format is exactly <answer>Your Answer</answer>."

    if mode == "a":
        instruction = "CRITICAL INSTRUCTION: Do not use <thinking> tags or think under any circumstances. Provide the response immediately as if your thinking budget is set to 0. Do not use reasoning steps."
        if category == "location identification":
            format_instr = "Provide ONLY the location using the format: <answer>country,administrative_area_level_1</answer>. The administrative_area_level_1 must be the full, formal name."
        elif format_type in ["multiple choice", "yes or no"]:
            format_instr = "Provide ONLY the option letter (A, B, C...) or Yes/No in the format: <answer>your answer</answer>."
        else:
            format_instr = "Provide ONLY the answer using the format: <answer>your answer</answer>."
        return f"{base_role} {instruction} {format_instr} {strict_format_suffix}"

    elif mode == "b":
        instruction = "You should first reason step by step in your mind to solve the problem. Describe your reasoning naturally. Wrap all your reasoning process inside <think></think> tags."
        if category == "location identification":
            format_instr = "After the </think> tag, provide ONLY the location using the format: <answer>country,administrative_area_level_1</answer>."
        elif format_type in ["multiple choice", "yes or no"]:
            format_instr = "After the </think> tag, provide ONLY the option letter or Yes/No in the format: <answer>your answer</answer>."
        else:
            format_instr = "After the </think> tag, provide ONLY the answer using the format: <answer>your answer</answer>."
        return f"{base_role} {instruction} {format_instr} {strict_format_suffix}"

    elif mode == "c":
        base_c_instruction = (
            "You are a helpful assistant skilled at solving problems with step-by-step reasoning. First, reason step by step in your mind and use visual clues from the image as needed.Put ALL reasoning inside a single pair of <think></think> tags."
        )
        if category == "location identification":
            format_instr = "The final answer MUST be in the format: <answer>country,administrative_area_level_1</answer>. The administrative_area_level_1 must be the full, formal name of the first-level administrative region. Output nothing else (no extra words, punctuation, or whitespace outside the tags)"
        elif format_type in ["multiple choice", "yes or no"]:
            format_instr = "The final answer MUST be only the option letter (e.g., A, B, C) or Yes/No, in the format: <answer>your answer</answer>."
        else:
            format_instr = "The final answer MUST be in the format: <answer>your answer</answer>."
        return f"{base_c_instruction} {format_instr} {strict_format_suffix}"

    else:
        raise ValueError(f"Unknown prompt mode: {mode}")


def build_user_prompt(category: str, question: str, mode: str) -> str:
    """
    Construct the user-facing prompt.
    Location Identification uses few-shot examples; all other categories use a plain question format.
    """
    if category.lower() == "location identification":
        location_question = "In which country and within which first-level administrative region of that country was this picture taken? Please answer in the format of <answer>country,administrative_area_level_1</answer>?"
        return get_prompt(mode) + location_question
    else:
        return f"Question: {question}"


def extract_answer_content(content: str) -> str:
    """Extract the text inside the first <answer>...</answer> tag."""
    try:
        match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
        return match.group(1).strip() if match else ""
    except Exception:
        return ""


def extract_image_clues(response: str):
    """Extract all <image clue>N: ... entries from the model response (Mode C)."""
    pattern = r"<image clue>\d+: (.*?)(?=<image clue>\d+:|</think>|<answer>|\n\n|$)"
    clues = re.findall(pattern, response, re.DOTALL)
    return [match.strip() for match in clues]


def image_to_base64_url(image: Image.Image) -> str:
    """Encode a PIL Image to a base64 data URL, preserving the original format where possible."""
    buffered = BytesIO()
    fmt = image.format or "PNG"
    image.save(buffered, format=fmt)
    base64_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{base64_str}"


def execute_prediction(
        image_path: str,
        category: str,
        question: str,
        format_type: str,
        model_name: str,
        api_client: OpenAI,
        prompt_mode: str,
        max_retries: int = 3,
        base_delay: int = 2
):
    """
    Run a single inference call with exponential-backoff retry.
    Returns the raw model response string, or an '[Error]: ...' string on failure.
    """
    if not os.path.exists(image_path):
        return f"[Error]: image not found: {image_path}"

    try:
        image = Image.open(image_path)
        image_url = image_to_base64_url(image)
    except Exception as e:
        return f"[Error]: failed to load image: {str(e)}"

    try:
        system_prompt = get_system_prompt(category, format_type, prompt_mode)
        user_prompt = build_user_prompt(category, question, prompt_mode)
    except ValueError as e:
        return f"[Error]: failed to build prompt: {str(e)}"

    prompt_messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": user_prompt}
        ]}
    ]

    for attempt in range(max_retries + 1):
        try:
            completion = api_client.chat.completions.create(
                model=model_name,
                messages=prompt_messages,
                temperature=0.1,
                max_tokens=10240,
                timeout=120
            )
            return completion.choices[0].message.content

        except Exception as e:
            if attempt == max_retries:
                return f"[Error]: max retries reached. Last error: {str(e)}"
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            time.sleep(delay)


def load_dataset_from_disk(dataset_root: str):
    """Load and merge all JSON annotation files under dataset_root."""
    dataset = []
    print(f"[Main] Loading dataset from {dataset_root} ...")
    if not os.path.isdir(dataset_root):
        print(f"[Main] Error: directory not found: {dataset_root}")
        return None

    for file in sorted(os.listdir(dataset_root)):
        if file.endswith(".json"):
            file_path = os.path.join(dataset_root, file)
            try:
                with open(file_path, "r", encoding='utf-8') as f:
                    dataset.extend(json.load(f))
            except Exception as e:
                print(f"[Main] Warning: failed to load {file}: {e}")
    return dataset


def run_model_evaluation(
        model_name: str,
        full_dataset: list,
        dataset_root: str,
        workers_per_model: int,
        prompt_mode: str
):
    """
    Run inference for a single model over the full dataset.
    Supports checkpoint resume: already-processed items (identified by category + filename)
    are skipped based on existing output files.
    """
    pid = os.getpid()
    print(f"[PID: {pid}] Starting: {model_name} | mode: {prompt_mode.upper()}")

    api_client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    model_name_safe = re.sub(r'[^a-zA-Z0-9_-]', '_', model_name)
    response_file = f"response_{model_name_safe}_mode_{prompt_mode}.jsonl"
    error_file = f"error_{model_name_safe}_mode_{prompt_mode}.jsonl"

    CATEGORY_TO_FOLDER = {
        "location identification": "location",
        "spatial reasoning": "spatial",
        "science": "science",
        "daily commonsense reasoning": "daily_life"
    }

    # Resume: build a set of (category, filename) pairs already written to disk
    processed_keys = set()
    if os.path.exists(response_file):
        print(f"[PID: {pid} | {model_name}] Resuming from existing output ...")
        try:
            with open(response_file, "r", encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line)
                            key = (data.get("category_1", "").lower(), data["image_path"][0])
                            processed_keys.add(key)
                        except Exception:
                            pass
        except Exception:
            pass

    tasks_to_run = []
    for item in full_dataset:
        try:
            image_filename = item["image"][0]
            category_key = item["category_1"].lower()
            folder_name = CATEGORY_TO_FOLDER.get(category_key)
            if not folder_name:
                continue

            if (category_key, image_filename) in processed_keys:
                continue

            image_path = os.path.join(dataset_root, folder_name, image_filename)
            task_params = {
                "image_path": image_path,
                "category": item["category_1"],
                "question": item["question"],
                "format_type": item.get("format", ""),
                "model_name": model_name,
                "api_client": api_client,
                "prompt_mode": prompt_mode,
                "max_retries": 3
            }
            tasks_to_run.append({"item": item, "params": task_params})
        except Exception:
            continue

    total_tasks = len(tasks_to_run)
    if total_tasks == 0:
        return f"[PID: {pid} | {model_name}] Done (no new tasks)."

    print(f"[PID: {pid} | {model_name}] Running {total_tasks} tasks (mode={prompt_mode}) ...")

    with ThreadPoolExecutor(max_workers=workers_per_model) as executor:
        futures_to_task = {
            executor.submit(execute_prediction, **task["params"]): task
            for task in tasks_to_run
        }

        pbar = tqdm(as_completed(futures_to_task), total=total_tasks, desc=f"{model_name}[{prompt_mode}]", leave=False)

        for future in pbar:
            task = futures_to_task[future]
            item = task["item"]
            result = future.result()

            if result.startswith("[Error]"):
                with open(error_file, "a", encoding='utf-8') as f:
                    f.write(json.dumps({"image": item.get("image"), "error": result}, ensure_ascii=False) + "\n")
                continue

            output_data = {
                "image_path": item["image"],
                "question": item["question"],
                "category_1": item["category_1"],
                "category_2": item["category_2"],
                "format": item["format"],
                "language": item["language"],
                "ground_truth": item["ground_truth"],
                "prompt_mode": prompt_mode,
                "raw_response": result,
                "answer": extract_answer_content(result),
                "image_clues": extract_image_clues(result)
            }

            with open(response_file, "a", encoding='utf-8') as f:
                f.write(json.dumps(output_data, ensure_ascii=False) + "\n")

    return f"[PID: {pid} | {model_name}] Done."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DailyClue inference across one or more models.")
    parser.add_argument("--dataset", type=str, default="dataset",
                        help="Path to the dataset root directory.")
    parser.add_argument("--model_names", type=str, required=True,
                        help="Comma-separated list of model names (e.g. gpt-4o,gemini-2.5-flash).")
    parser.add_argument("--workers_per_model", type=int, default=3,
                        help="Number of concurrent threads per model.")
    parser.add_argument("--max_concurrent_models", type=int, default=None,
                        help="Maximum number of models to evaluate in parallel.")
    parser.add_argument("--prompt_mode", type=str, default="b", choices=["a", "b", "c"],
                        help="Prompt strategy: a=Direct, b=CoT, c=Clue-guided CoT (default: b).")

    args = parser.parse_args()

    full_dataset = load_dataset_from_disk(args.dataset)
    if not full_dataset:
        exit(1)

    model_list = [name.strip() for name in args.model_names.split(',') if name.strip()]
    max_processes = args.max_concurrent_models or len(model_list)

    print(f"\n[Main] Prompt mode: {args.prompt_mode.upper()}  (a=Direct | b=CoT | c=Clue-guided CoT)")
    print("-" * 50)

    with ProcessPoolExecutor(max_workers=max_processes) as process_executor:
        futures = {
            process_executor.submit(
                run_model_evaluation,
                model, full_dataset, args.dataset, args.workers_per_model, args.prompt_mode
            ): model
            for model in model_list
        }

        for future in as_completed(futures):
            print(f"  > {future.result()}")

    print("\n[Main] All tasks completed.")