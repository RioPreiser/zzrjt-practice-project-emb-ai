""" sentiment analysis """
import json
import requests

def sentiment_analyzer(text_to_analyse):
    """ requests to watson to determine the sentiment of the text """
    url = "https://sn-watson-sentiment-bert.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/SentimentPredict"
    header =  {"grpc-metadata-mm-model-id": "sentiment_aggregated-bert-workflow_lang_multi_stock"}
    json_input =  { "raw_document": { "text": text_to_analyse } }
    response = requests.post(url, json=json_input, headers = header)
    if response.status_code != 200:
        return None

    output = json.loads(response.text)

    return {"label": output["documentSentiment"]["label"],
            "score": output["documentSentiment"]["score"]}
