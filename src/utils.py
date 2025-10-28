# Helper functions for ABSA

import json
from typing import List, Dict
from src.base import AspectSentiment


def load_test_data(file_path: str) -> List[Dict]:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        all_samples = []
        for category, samples in data.items():
            if isinstance(samples, list):
                for sample in samples:
                    sample['category'] = category
                    all_samples.append(sample)
        return all_samples

    return data


def save_results(results: List[AspectSentiment], file_path: str):
    data = []
    for r in results:
        data.append({
            'aspect': r.aspect,
            'sentiment': r.sentiment,
            'confidence': r.confidence,
            'text_span': r.text_span
        })

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def calculate_accuracy(predictions: List[AspectSentiment],
                       expected: List[Dict]) -> float:
    if not expected:
        return 0.0

    correct = 0
    total = len(expected)

    for exp in expected:
        for pred in predictions:
            if pred.aspect.lower() == exp['aspect'].lower():
                if pred.sentiment.lower() == exp['sentiment'].lower():
                    correct += 1
                break

    return correct / total if total > 0 else 0.0


def print_results(results: List[AspectSentiment], text: str = None):
    if text:
        print(f"\nText: {text}")

    print("\nResults:")
    print("-" * 60)
    for r in results:
        print(f"Aspect: {r.aspect:15} | Sentiment: {r.sentiment:8} | Confidence: {r.confidence:.2f}")
    print("-" * 60)


def compare_results(results_dict: Dict[str, List[AspectSentiment]]) -> Dict:

    comparison = {
        'num_aspects': {},
        'avg_confidence': {},
        'sentiment_distribution': {}
    }

    for name, results in results_dict.items():
        comparison['num_aspects'][name] = len(results)

        if results:
            comparison['avg_confidence'][name] = sum(r.confidence for r in results) / len(results)
        else:
            comparison['avg_confidence'][name] = 0.0

        comparison['sentiment_distribution'][name] = get_sentiment_distribution(results)

    return comparison


def calculate_metrics(predictions: List[AspectSentiment],
                     ground_truth: List[Dict]) -> Dict[str, float]:

    if not ground_truth:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'accuracy': 0.0}

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    pred_aspects = {(p.aspect.lower(), p.sentiment.lower()) for p in predictions}
    true_aspects = {(gt['aspect'].lower(), gt['sentiment'].lower()) for gt in ground_truth}

    true_positives = len(pred_aspects & true_aspects)
    false_positives = len(pred_aspects - true_aspects)
    false_negatives = len(true_aspects - pred_aspects)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = calculate_accuracy(predictions, ground_truth)

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy
    }


def format_results(results: List[AspectSentiment]) -> str:
    if not results:
        return "No results found."

    output = []
    output.append("-" * 70)
    output.append(f"{'Aspect':<20} | {'Sentiment':<10} | {'Confidence':<10}")
    output.append("-" * 70)

    for r in results:
        output.append(f"{r.aspect:<20} | {r.sentiment:<10} | {r.confidence:>10.2f}")

    output.append("-" * 70)
    output.append(f"Total aspects found: {len(results)}")

    return "\n".join(output)


def create_comparison_table(results_dict: Dict[str, List[AspectSentiment]]) -> str:
    comparison = compare_results(results_dict)

    output = []
    output.append("\n" + "=" * 80)
    output.append("ANALYZER COMPARISON")
    output.append("=" * 80)
    output.append(f"\n{'Analyzer':<20} | {'# Aspects':<12} | {'Avg Confidence':<15}")
    output.append("-" * 80)

    for name in results_dict.keys():
        num_aspects = comparison['num_aspects'][name]
        avg_conf = comparison['avg_confidence'][name]
        output.append(f"{name:<20} | {num_aspects:<12} | {avg_conf:<15.3f}")

    output.append("-" * 80)

    # Sentiment distribution
    output.append("\nSENTIMENT DISTRIBUTION:")
    output.append("-" * 80)
    output.append(f"{'Analyzer':<20} | {'Positive':<10} | {'Negative':<10} | {'Neutral':<10}")
    output.append("-" * 80)

    for name in results_dict.keys():
        dist = comparison['sentiment_distribution'][name]
        output.append(f"{name:<20} | {dist['positive']:<10} | {dist['negative']:<10} | {dist['neutral']:<10}")

    output.append("=" * 80)

    return "\n".join(output)


def benchmark_analyzer(analyzer, test_texts: List[str], num_runs: int = 3) -> Dict:

    import time

    times = []
    total_aspects = 0

    for _ in range(num_runs):
        start_time = time.time()

        for text in test_texts:
            results = analyzer.analyze(text)
            total_aspects += len(results)

        elapsed = time.time() - start_time
        times.append(elapsed)

    avg_aspects = total_aspects / (num_runs * len(test_texts))

    return {
        'avg_time': sum(times) / len(times),
        'min_time': min(times),
        'max_time': max(times),
        'avg_aspects_per_text': avg_aspects,
        'total_texts': len(test_texts)
    }


def get_sentiment_distribution(results: List[AspectSentiment]) -> Dict[str, int]:

    distribution = {
        'positive': 0,
        'negative': 0,
        'neutral': 0
    }

    for r in results:
        sentiment = r.sentiment.lower()
        if sentiment in distribution:
            distribution[sentiment] += 1

    return distribution
