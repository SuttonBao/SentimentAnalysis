from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class VADER:
    def __init__(self):
        self.lexicon_model = SentimentIntensityAnalyzer()
        
    def analyse_sentiment_of_a_sentence(self, sentence: str) -> int:
        sentiment_scores = self.lexicon_model.polarity_scores(sentence)
        
        sentiment_compound_score = sentiment_scores['compound']
        
        if sentiment_compound_score > 0:
            return 1
        else:
            return 0
    
    def analyse_sentiment_for_list_of_sentences(self, sentences: list[str]) -> list[int]:
        sentiment_results = []
        for sentence in sentences:
            result = self.analyse_sentiment_of_a_sentence(sentence)
            sentiment_results.append(result)
        
        return sentiment_results  
        
        
        