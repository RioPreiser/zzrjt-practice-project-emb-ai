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

if __name__ == '__main__':
    unittest.main()