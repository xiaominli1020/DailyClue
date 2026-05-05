import argparse
import json
import os
from openai import OpenAI
import Levenshtein
import re
import time
import random
from tqdm import tqdm

NUMERIC_ONLY_PATTERN = re.compile(r'^[+-]?\d+(?:\.\d+)?$')
MONTH_PATTERN = re.compile(
    r'\b('
    r'january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|'
    r'august|aug|september|sept|sep|october|oct|november|nov|december|dec'
    r')\b',
    re.IGNORECASE
)
DAY_PATTERN = re.compile(r'(\d{1,2})(?:st|nd|rd|th)?')


def extract_month_day(text):
    """Extract a normalized (month_abbr, day) tuple from a date string, or return None."""
    if not text:
        return None

    month_match = MONTH_PATTERN.search(text)
    day_match = DAY_PATTERN.search(text)

    if not month_match or not day_match:
        return None

    month = month_match.group(1).lower()[:3]
    try:
        day = int(day_match.group(1))
    except ValueError:
        return None

    return month, day


openai_api_key = os.environ.get("OPENAI_API_KEY", "")
openai_api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")

if not openai_api_key:
    print("警告: OPENAI_API_KEY 环境变量未设置。")
    print("脚本可以继续运行，但 'open-ended' 类型的答案评测将失败。")

judge_client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)


def standardize_region_name(region):
    """Strip common administrative suffixes for fuzzy region comparison."""
    region = region.lower().strip()
    suffixes = [
        ' province', ' sheng', ' län', ' oblast', ' governorate', ' city',
        ' province', ' state', ' territory', ' region', ' district'
    ]
    for suffix in suffixes:
        if region.endswith(suffix):
            region = region[:-len(suffix)]
    return region.strip()


def compare_region_words(pred_words, true_words):
    """
    Check whether all words in pred_words have a near-match in true_words
    using Levenshtein distance < 3.
    """
    if not pred_words or not true_words:
        return False

    matched_true_words = set()

    for pred_word in pred_words:
        found_match = False
        for i, true_word in enumerate(true_words):
            if i in matched_true_words:
                continue
            if Levenshtein.distance(pred_word, true_word) < 3:
                matched_true_words.add(i)
                found_match = True
                break
        if not found_match:
            return False

    return len(matched_true_words) == len(true_words)


def verify_location(answer, ground_truth):
    """
    Verify a predicted location against the ground truth.
    Accepts aliases separated by '/' in the ground truth region field.
    Returns (score, reason) where score is 1.0 (correct) or 0.0 (incorrect).
    """
    try:
        pred_parts = [x.strip().strip('$').lower() for x in answer.split(',')]
        if len(pred_parts) < 2:
            return 0.0, "format_error_incomplete"
        pred_country, pred_region = pred_parts[0], pred_parts[1]

        gt_parts = [x.strip().lower() for x in ground_truth.split(',')]
        true_country, true_regions = gt_parts[0], gt_parts[1]

    except (ValueError, IndexError):
        return 0.0, "mismatched_format"

    if pred_country != true_country:
        return 0.0, "mismatched_country"

    pred_region = standardize_region_name(pred_region)
    pred_words = [x.strip() for x in pred_region.split()]

    for true_region in true_regions.split('/'):
        true_region = standardize_region_name(true_region)
        true_words = [x.strip() for x in true_region.split()]

        if compare_region_words(pred_words, true_words):
            return 1.0, "exact_match"

    return 0.0, "mismatched_region"


def judge_answer_choice(predicted_answer, ground_truth):
    """Score a multiple-choice answer. Returns (1.0, reason) on match, (0.0, reason) otherwise."""
    pred_clean = predicted_answer.strip().upper()
    gt_clean = ground_truth.strip().upper()

    if pred_clean == gt_clean:
        return 1.0, "exact_match"

    gt_match = re.match(r"^\(?([A-D])\)?", gt_clean)
    pred_match = re.match(r"^\(?([A-D])\)?", pred_clean)
    if gt_match and pred_match and gt_match.group(1) == pred_match.group(1):
        return 1.0, "choice_match"

    return 0.0, "mismatched"


def judge_answer_yes_no(predicted_answer, ground_truth):
    """Score a yes/no answer. Returns (1.0, reason) on match, (0.0, reason) otherwise."""
    pred_clean = predicted_answer.strip().lower()
    gt_clean = ground_truth.strip().lower()

    if pred_clean == gt_clean:
        return 1.0, "exact_match"

    if not pred_clean:
        return 0.0, "mismatched_empty_prediction"

    if gt_clean not in ['yes', 'no']:
        return 0.0, "mismatched_invalid_gt"

    if gt_clean in pred_clean:
        return 1.0, "contains_match"

    return 0.0, "mismatched"


def get_judge_chat_template():
    return """
Below are two answers to a common sense reasoning question. [Question] is the question, [Standard Answer] is the ground truth answer, and [Model Answer] is the answer predicted by a model. Determine whether these two answers are consistent.

Note that [Model Answer] is consistent with [Standard Answer] whenever they are essentially the same in meaning. Consider the following cases:
1. Exact match: "December 22nd" and "December 22nd"
2. Equivalent expressions: "Yes" and "Yes, it is", "No" and "No, it is not"
3. Different formats but same meaning: "14" and "14个", "142元" and "142 yuan"
4. Case insensitive: "Christmas" and "christmas"

If they are consistent, Judgement is 1; if they are different, Judgement is 0.
You must output exactly one character: either 1 or 0. Do not include any other text, punctuation, explanation, or leave the output empty.\n\n
"""


def get_judge_examples():
    example_1 = """
[Question]: What's the date of the first Monday after the game?
[Standard Answer]: December 22nd
[Model Answer]: December 22nd
Judgement:
1
"""
    return [example_1]


def get_judge_prompt(predicted_answer, ground_truth, question):
    examples = get_judge_examples()
    chat_template = get_judge_chat_template()
    demo_prompt = chat_template
    for example in examples:
        demo_prompt += example + '\n\n'

    test_prompt = f"""
[Question]: {question}
[Standard Answer]: {ground_truth}
[Model Answer]: {predicted_answer}
Judgement:"""

    return f'{demo_prompt}{test_prompt}'


def judge_answer_open_ended(predicted_answer, ground_truth, question, judge_model="gemini-2.5-flash-thinking",
                            max_retries=3, base_delay=2):
    """
    Score an open-ended answer using rule-based shortcuts first (exact match, numeric, date),
    then fall back to an LLM judge with exponential-backoff retry.
    Returns (score, reason).
    """
    pred_clean = predicted_answer.strip().lower()
    gt_clean = ground_truth.strip().lower()

    if pred_clean == gt_clean:
        return 1.0, "exact_match"

    if NUMERIC_ONLY_PATTERN.fullmatch(pred_clean) and NUMERIC_ONLY_PATTERN.fullmatch(gt_clean):
        try:
            if float(pred_clean) == float(gt_clean):
                return 1.0, "numeric_match"
            return 0.0, "numeric_mismatch"
        except ValueError:
            pass

    pred_month_day = extract_month_day(predicted_answer)
    gt_month_day = extract_month_day(ground_truth)
    if pred_month_day and gt_month_day:
        if pred_month_day == gt_month_day:
            return 1.0, "date_match"
        return 0.0, "date_mismatch"

    if not openai_api_key:
        print("警告: 无法调用 Judge Model (API Key 未设置)。该开放式问题计为错误。")
        return 0.0, "api_key_missing"

    full_prompt = get_judge_prompt(predicted_answer, ground_truth, question)

    for attempt in range(max_retries + 1):
        try:
            chat_response = judge_client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": (
                        "You are a strict binary judge. Read the provided question, standard answer, and model answer. If they express the same meaning, reply with the single digit 1. If they differ or you are unsure, reply with the single digit 0. Never leave the reply empty."
                    )},
                    {"role": "user", "content": full_prompt},
                ],
                temperature=0.3,
                max_tokens=512,
                timeout=60
            )
            response = chat_response.choices[0].message.content.strip()

            if not response:
                if attempt == max_retries:
                    return 0.0, "empty_response"
                continue

            if 'Judgement:' in response:
                response = response.split('Judgement:')[-1].strip()

            response_clean = ''.join(ch for ch in response if ch in {'0', '1'})

            if response_clean:
                if response_clean[0] == '1':
                    return 1.0, "model_judge"
                else:
                    return 0.0, "model_judge"

            if attempt == max_retries:
                return 0.0, "达到最大重试次数"

        except Exception as e:
            if attempt == max_retries:
                return 0.0, "api_error"
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            time.sleep(delay)

    return 0.0, "max_retries_reached"


def safe_division(numerator, denominator):
    """Return (numerator / denominator) * 100, or 0.0 if denominator is zero."""
    if denominator == 0:
        return 0.0
    return (numerator / denominator) * 100.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DailyClue inference results.")
    parser.add_argument(
        "--predicted_file", type=str, required=True,
        help="来自 inference.py 的预测结果 JSONL 文件（必填）"
    )
    parser.add_argument(
        "--output_file", type=str, default=None,
        help="保存评测详情的 JSONL 文件路径。如果不指定，将自动在预测文件名前加上 eval_result_ 前缀。"
    )
    parser.add_argument('--model_name', type=str, default="gpt-4o-mini",
                        help='用于开放式问题评测的 Judge Model 名称（默认: gpt-4o-mini）')
    parser.add_argument('--overwrite', action='store_true', help='是否强制覆盖现有的输出文件，重新开始评测')

    args = parser.parse_args()

    output_path = args.output_file
    if not output_path:
        base_name = os.path.basename(args.predicted_file)
        dir_name = os.path.dirname(args.predicted_file)
        output_path = os.path.join(dir_name, f"eval_result_{base_name}")

    print(f"评测结果将保存至: {output_path}")

    # 读取输入文件
    predicted_results = []
    if not os.path.exists(args.predicted_file):
        print(f"错误: 预测文件未找到: {args.predicted_file}")
        exit(1)

    print(f"正在从 {args.predicted_file} 加载预测结果...")
    try:
        with open(args.predicted_file, "r", encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        predicted_results.append(json.loads(line))
                    except json.JSONDecodeError:
                        print(f"警告: 跳过无效的 JSON 行: {line.strip()}")
    except Exception as e:
        print(f"读取文件时出错: {e}")
        exit(1)

    total_count = len(predicted_results)
    if total_count == 0:
        print("错误: 文件中没有可评测的结果。")
        exit(1)

    counters = {
        "location identification": {"correct": 0, "total": 0},
        "daily commonsense reasoning": {"correct": 0, "total": 0},
        "spatial reasoning": {"correct": 0, "total": 0},
        "science": {"correct": 0, "total": 0},
    }

    # ---断点续评逻辑 ---
    start_index = 0
    file_mode = "w"

    if os.path.exists(output_path) and not args.overwrite:
        print("Resuming from existing output file ...")
        try:
            with open(output_path, "r", encoding='utf-8') as f_exist:
                for line in f_exist:
                    if line.strip():
                        try:
                            record = json.loads(line)
                            start_index += 1

                            # 恢复统计数据
                            category = record.get("category_1", "").lower()
                            is_correct = record.get("is_correct", False)

                            if category not in counters:
                                counters[category] = {"correct": 0, "total": 0}

                            counters[category]["total"] += 1
                            if is_correct:
                                counters[category]["correct"] += 1

                        except json.JSONDecodeError:
                            continue

            if start_index > 0:
                print(f"已恢复进度: 跳过前 {start_index} 个已评测样本")
                file_mode = "a"
            else:
                print("输出文件为空，将从头开始。")
        except Exception as e:
            print(f"Failed to read existing progress ({e}), starting from scratch.")
            start_index = 0
            counters = {
                "location identification": {"correct": 0, "total": 0},
                "daily commonsense reasoning": {"correct": 0, "total": 0},
                "spatial reasoning": {"correct": 0, "total": 0},
                "science": {"correct": 0, "total": 0},
            }
    elif args.overwrite:
        print("--overwrite specified, restarting from scratch.")

    if start_index >= total_count:
        print("All samples already evaluated. Printing final summary.")

    # 打开输出文件准备写入
    try:
        with open(output_path, file_mode, encoding='utf-8') as f_out:

            for i in tqdm(range(start_index, total_count), total=total_count, initial=start_index,
                          desc="Evaluating"):
                item = predicted_results[i]

                try:
                    category = item.get("category_1", "").lower()

                    if category not in counters:
                        counters[category] = {"correct": 0, "total": 0}

                    answer = item.get("answer", "").strip()
                    ground_truth = item.get("ground_truth", "").strip()
                    format_type = item.get("format", "").lower()

                    result = 0.0
                    reason = "unknown_category"

                    # dispatch to the appropriate scoring function
                    if category == "location identification":
                        result, reason = verify_location(answer, ground_truth)

                    elif category == "spatial reasoning":
                        if format_type == "multiple choice":
                            result, reason = judge_answer_choice(answer, ground_truth)
                        elif format_type == "yes or no":
                            result, reason = judge_answer_yes_no(answer, ground_truth)
                        else:
                            result, reason = judge_answer_choice(answer, ground_truth)

                    elif category == "science":
                        if format_type == "multiple choice":
                            result, reason = judge_answer_choice(answer, ground_truth)
                        elif format_type == "yes or no":
                            result, reason = judge_answer_yes_no(answer, ground_truth)
                        elif format_type == "open-ended":
                            result, reason = judge_answer_open_ended(answer, ground_truth, item["question"],
                                                                     judge_model=args.model_name)
                        else:
                            result, reason = judge_answer_choice(answer, ground_truth)

                    elif category == "daily commonsense reasoning":
                        if format_type == "multiple choice":
                            result, reason = judge_answer_choice(answer, ground_truth)
                        elif format_type == "yes or no":
                            result, reason = judge_answer_yes_no(answer, ground_truth)
                        elif format_type == "open-ended":
                            result, reason = judge_answer_open_ended(answer, ground_truth, item["question"],
                                                                     judge_model=args.model_name)
                        else:
                            result, reason = judge_answer_choice(answer, ground_truth)

                    # 更新统计
                    if category in counters:
                        counters[category]["total"] += 1
                        if result == 1.0:
                            counters[category]["correct"] += 1

                    output_record = item.copy()
                    output_record["evaluation_score"] = result
                    output_record["evaluation_reason"] = reason
                    output_record["is_correct"] = (result == 1.0)


                    f_out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                    f_out.flush()

                except Exception as e:
                    print(f"\n评测第 {i} 项时出错: {e}")
                    error_record = item.copy()
                    error_record["evaluation_error"] = str(e)
                    f_out.write(json.dumps(error_record, ensure_ascii=False) + "\n")

                    if category in counters:
                        counters[category]["total"] += 1

    except Exception as e:
        print(f"写入输出文件时发生致命错误: {e}")
        exit(1)

    print("\n" + "=" * 60)
    print(f"{'Category':<30} | {'Total':<8} | {'Correct':<8} | {'Acc (%)':<8}")
    print("-" * 60)

    total_correct_count = 0
    total_items_count = 0

    for category, counts in counters.items():
        if counts["total"] > 0:
            total_correct_count += counts["correct"]
            total_items_count += counts["total"]
            accuracy = safe_division(counts["correct"], counts["total"])
            print(f"{category.title():<30} | {counts['total']:<8} | {counts['correct']:<8} | {accuracy:.2f}%")

    print("-" * 60)
    total_accuracy = safe_division(total_correct_count, total_items_count)
    print(f"{'OVERALL':<30} | {total_items_count:<8} | {total_correct_count:<8} | {total_accuracy:.2f}%")
    print("=" * 60)
    print(f"详细评测结果已保存至: {output_path}")