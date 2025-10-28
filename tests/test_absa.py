import unittest
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import HuggingFaceABSAAnalyzer
from src.llm_absa import LLMABSAAnalyzer
from src.base import AspectSentiment

class TestLexiconABSA(unittest.TestCase):
    """Test Lexicon-based ABSA implementation"""

    def setUp(self):
        self.analyzer = LexiconABSA()

    def test_analyze_simple_text(self):
        text = "The pizza was delicious."
        results = self.analyzer.analyze(text)

        self.assertIsInstance(results, list)
        self.assertTrue(len(results) > 0)
        self.assertIsInstance(results[0], AspectSentiment)

    def test_analyze_mixed_sentiment(self):
        text = "The pizza was delicious but the service was terrible."
        results = self.analyzer.analyze(text)

        self.assertTrue(len(results) >= 2)

        aspects = [r.aspect for r in results]
        self.assertIn('pizza', aspects)
        self.assertIn('service', aspects)

    def test_result_structure(self):
        text = "The food is great."
        results = self.analyzer.analyze(text)

        for r in results:
            self.assertIsInstance(r.aspect, str)
            self.assertIsInstance(r.sentiment, str)
            self.assertIsInstance(r.confidence, float)
            self.assertIn(r.sentiment, ['positive', 'negative', 'neutral'])
            self.assertGreaterEqual(r.confidence, 0.0)
            self.assertLessEqual(r.confidence, 1.0)


class TestTransformerABSA(unittest.TestCase):
    """Test Transformer-based ABSA implementation"""

    def setUp(self):
        self.analyzer = HuggingFaceABSAAnalyzer()

    def test_analyze_with_aspects(self):
        text = "The pizza was delicious but the service was terrible."
        aspects = ["pizza", "service"]
        results = self.analyzer.analyze(text, aspects=aspects)

        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], AspectSentiment)

    def test_analyze_without_aspects(self):
        text = "The food is amazing."
        results = self.analyzer.analyze(text)

        self.assertIsInstance(results, list)
        self.assertTrue(len(results) > 0)

    def test_result_confidence(self):
        text = "The camera quality is excellent."
        aspects = ["camera quality"]
        results = self.analyzer.analyze(text, aspects=aspects)

        self.assertGreaterEqual(results[0].confidence, 0.0)
        self.assertLessEqual(results[0].confidence, 1.0)


class TestLLMABSA(unittest.TestCase):
    """Test LLM-based ABSA implementation"""

    def setUp(self):
        self.analyzer = LLMABSAAnalyzer()

    def test_build_prompt(self):
        text = "The pizza was great."
        prompt = self.analyzer.build_prompt(text)

        self.assertIsInstance(prompt, str)
        self.assertIn(text, prompt)
        self.assertIn("JSON", prompt)

    def test_build_prompt_with_aspects(self):
        text = "The pizza was great."
        aspects = ["pizza"]
        prompt = self.analyzer.build_prompt(text, aspects=aspects)

        self.assertIn("pizza", prompt)

    def test_build_prompt_with_few_shot(self):
        text = "The pizza was great."
        examples = [
            # Simple
            {
                "text": "The coffee was perfect and served hot.",
                "labels": [
                    {"aspect": "coffee", "sentiment": "positive", "confidence": 0.95}
                ]
            },

            # Complex - multiple aspects
            {
                "text": "The phone’s camera is amazing, but the battery drains too quickly and the speakers are mediocre.",
                "labels": [
                    {"aspect": "camera", "sentiment": "positive", "confidence": 0.9},
                    {"aspect": "battery", "sentiment": "negative", "confidence": 0.85},
                    {"aspect": "speakers", "sentiment": "negative", "confidence": 0.8}
                ]
            },

            # Edge - Sarcastic
            {
                "text": "Wonderful, the printer jammed again right before the deadline.",
                "labels": [
                    {"aspect": "printer", "sentiment": "negative", "confidence": 0.9}
                ]
            },

            # Medium complexity - mixed sentiments
            {
                "text": "The hotel room was spacious but the Wi-Fi barely worked, and the towels were rough.",
                "labels": [
                    {"aspect": "room", "sentiment": "positive", "confidence": 0.9},
                    {"aspect": "Wi-Fi", "sentiment": "negative", "confidence": 0.85},
                    {"aspect": "towels", "sentiment": "negative", "confidence": 0.8}
                ]
            }
        ]
        prompt = self.analyzer.build_prompt(text, few_shot_examples=examples)

        self.assertIn("pizza", prompt)
        self.assertIn("Example", prompt)


def run_all_tests():
    """Run all test suites"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestLexiconABSA))
    suite.addTests(loader.loadTestsFromTestCase(TestTransformerABSA))
    suite.addTests(loader.loadTestsFromTestCase(TestLLMABSA))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == '__main__':
    print("Running ABSA Unit Tests...")
    print("=" * 60)
    result = run_all_tests()
    print("\n" + "=" * 60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
