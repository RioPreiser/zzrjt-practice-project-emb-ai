import unittest
from SentimentAnalysis.sentiment_analysis import sentiment_analyzer

class TestSentimentAnalysis(unittest.TestCase):
    def test_positiv(self):
        response = sentiment_analyzer("I love all my cats and dogs")
        self.assertGreater(response["score"], 0.5)
        self.assertEqual(response["label"], "SENT_POSITIVE")

    def test_negative(self):
        response = sentiment_analyzer("I will kill all my cats and dogs")
        self.assertLess(response["score"], -0.5)
        self.assertEqual(response["label"], "SENT_NEGATIVE")

    def test_neutral(self):
        response = sentiment_analyzer("I am neutral with Python")
        self.assertLess(response["score"], 0.5)
        self.assertGreater(response["score"], -0.5)
        self.assertEqual(response["label"], "SENT_NEUTRAL")

    def test_error(self):
        response = sentiment_analyzer("")
        self.assertIsNone(response)

if __name__ == '__main__':
    unittest.main()