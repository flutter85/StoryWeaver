import argparse
import json
import statistics
import time
from pathlib import Path

from game_state import GameState
from intent_config import INTENT_LABELS
from intent_recognition import IntentRecognizer
from plot_consistency import PlotConsistencyManager
from prompts import PromptTemplate
from text_generation import StoryGenerator


def load_intent_dataset(path):
    records = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = str(item.get("text", "")).strip()
            label = str(item.get("label", "")).strip().upper()
            if text and label in INTENT_LABELS:
                records.append({"text": text, "label": label})
    if not records:
        raise ValueError("No valid records found in the intent dataset.")
    return records


def evaluate_intent_matching(intent_recognizer, dataset):
    total = len(dataset)
    correct = 0

    per_label_total = {label: 0 for label in INTENT_LABELS}
    per_label_correct = {label: 0 for label in INTENT_LABELS}

    for item in dataset:
        gold = item["label"]
        prediction = intent_recognizer.recognize(item["text"])

        per_label_total[gold] += 1
        if prediction == gold:
            correct += 1
            per_label_correct[gold] += 1

    overall_accuracy = correct / total if total else 0.0

    per_label_accuracy = {}
    for label in INTENT_LABELS:
        label_total = per_label_total[label]
        per_label_accuracy[label] = (per_label_correct[label] / label_total) if label_total else 0.0

    return {
        "overall_accuracy": overall_accuracy,
        "correct": correct,
        "total": total,
        "per_label_accuracy": per_label_accuracy,
    }


def generate_one_turn(game_state, intent_recognizer, story_generator, consistency_manager, player_input):
    recognize_result = intent_recognizer.recognize_choice(player_input, current_options=None)
    intent = recognize_result["intent"]

    branch_summary = game_state.build_branch_summary(intent)
    prompt = PromptTemplate.get_story_generation_prompt(
        world_setting=game_state.world_setting,
        history=game_state.get_recent_history(num_turns=5),
        current_action=player_input,
        state_summary=game_state.get_state_summary(),
        branch_summary=branch_summary,
    )

    started = time.perf_counter()
    draft_story = story_generator.generate_story(prompt)
    consistency_result = consistency_manager.validate_story(
        world_setting=game_state.world_setting,
        history=game_state.get_recent_history(num_turns=5),
        story_text=draft_story,
        current_state=game_state.story_state,
    )
    ended = time.perf_counter()

    final_story = consistency_result["story"]
    state_update = consistency_manager.extract_state_update(
        world_setting=game_state.world_setting,
        history=game_state.get_recent_history(num_turns=5),
        story_text=final_story,
        current_state=game_state.story_state,
    )
    state_update["scene_state"] = game_state.infer_scene_state(
        final_story,
        game_state.predict_next_scene(intent),
    )

    game_state.add_turn(final_story, player_input)
    game_state.apply_state_update(state_update)

    return {
        "latency_seconds": ended - started,
        "issue_count": len(consistency_result["issues"]),
        "repaired": bool(consistency_result["repaired"]),
        "intent": intent,
        "story": final_story,
    }


def evaluate_generation_responsiveness(script_path, max_turns=None):
    samples = []
    with Path(script_path).open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                samples.append(line)

    if not samples:
        raise ValueError("No player actions found in script file.")

    if max_turns is not None:
        samples = samples[:max_turns]

    game_state = GameState()
    game_state.add_turn(
        "You wake up in an unfamiliar forest. Sunlight filters through the leaves, and a winding path stretches out ahead.",
        "Game Start",
    )

    intent_recognizer = IntentRecognizer()
    story_generator = StoryGenerator()
    consistency_manager = PlotConsistencyManager()

    turn_metrics = []
    for user_input in samples:
        try:
            result = generate_one_turn(
                game_state,
                intent_recognizer,
                story_generator,
                consistency_manager,
                player_input=user_input,
            )
            turn_metrics.append(result)
        except Exception as error:
            turn_metrics.append(
                {
                    "latency_seconds": None,
                    "issue_count": None,
                    "repaired": None,
                    "intent": None,
                    "story": "",
                    "error": str(error),
                }
            )

    successful = [item for item in turn_metrics if item.get("latency_seconds") is not None]
    failed = [item for item in turn_metrics if item.get("latency_seconds") is None]

    latencies = [item["latency_seconds"] for item in successful]
    issue_counts = [item["issue_count"] for item in successful]
    repaired_count = sum(1 for item in successful if item["repaired"])

    return {
        "turns_total": len(turn_metrics),
        "turns_successful": len(successful),
        "turns_failed": len(failed),
        "latency": {
            "mean": statistics.mean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "min": min(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "consistency": {
            "mean_issues_per_turn": statistics.mean(issue_counts) if issue_counts else None,
            "repaired_turn_ratio": (repaired_count / len(successful)) if successful else None,
        },
        "failures": [item.get("error", "") for item in failed],
    }


def evaluate_user_experience_proxies(generation_report):
    total = generation_report["turns_total"]
    successful = generation_report["turns_successful"]

    success_ratio = (successful / total) if total else 0.0
    latency_mean = generation_report["latency"]["mean"]
    repaired_ratio = generation_report["consistency"]["repaired_turn_ratio"]

    if latency_mean is None:
        responsiveness_score = 0.0
    elif latency_mean <= 3.0:
        responsiveness_score = 1.0
    elif latency_mean <= 8.0:
        responsiveness_score = 0.7
    else:
        responsiveness_score = 0.4

    coherence_penalty = repaired_ratio if repaired_ratio is not None else 1.0
    immersion_score = max(0.0, 0.6 * success_ratio + 0.4 * responsiveness_score - 0.2 * coherence_penalty)

    return {
        "turn_completion_ratio": success_ratio,
        "responsiveness_score": responsiveness_score,
        "immersion_proxy_score": immersion_score,
    }


def run_full_evaluation(
    intent_data_path: str = "data/intent_training.jsonl",
    play_script_path: str = "data/eval_play_script.txt",
    max_turns: int = 6,
) -> dict:
    """Run complete evaluation and return report dictionary.
    
    Used by both CLI and Gradio UI.
    
    Args:
        intent_data_path: Path to intent evaluation dataset in JSONL format
        play_script_path: Path to player action script (one per line)
        max_turns: Maximum number of script turns to evaluate
        
    Returns:
        Dictionary with intent_matching_accuracy, generation_responsiveness, and user_experience_proxy
    """
    intent_dataset = load_intent_dataset(intent_data_path)
    intent_recognizer = IntentRecognizer()
    intent_report = evaluate_intent_matching(intent_recognizer, intent_dataset)

    generation_report = evaluate_generation_responsiveness(play_script_path, max_turns=max_turns)
    ux_report = evaluate_user_experience_proxies(generation_report)

    full_report = {
        "intent_matching_accuracy": intent_report,
        "generation_responsiveness": generation_report,
        "user_experience_proxy": ux_report,
    }

    return full_report


def main():
    parser = argparse.ArgumentParser(description="Evaluate StoryWeaver performance.")
    parser.add_argument(
        "--intent-data",
        default="data/intent_training.jsonl",
        help="Path to intent evaluation dataset in JSONL format.",
    )
    parser.add_argument(
        "--play-script",
        default="data/eval_play_script.txt",
        help="Path to a plain-text script with one player action per line.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=6,
        help="Maximum number of script turns to evaluate.",
    )
    parser.add_argument(
        "--output",
        default="evaluation_report.json",
        help="Output path for JSON report.",
    )

    args = parser.parse_args()

    full_report = run_full_evaluation(
        intent_data_path=args.intent_data,
        play_script_path=args.play_script,
        max_turns=args.max_turns,
    )

    output_path = Path(args.output)
    output_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Performance evaluation completed.")
    print(json.dumps(full_report, ensure_ascii=False, indent=2))
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
