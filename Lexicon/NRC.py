from nrclex import NRCLex

class NRC:
    def __init__(self):
        self.NRC_model = NRCLex()
        self.label_map = {
            'sadness': 0,
            'joy': 1,
            'love': 2, 
            'anger': 3,
            'fear': 4,
            'surprise': 5
        }
        
    def analyse_sentiment_of_a_sentence(self, sentence: str) -> int:
        self.NRC_model.load_raw_text(sentence)

        scores = self.NRC_model.raw_emotion_scores
        
        pos_score = scores.get('positive', 0)
        neg_score = scores.get('negative', 0)
        
        if pos_score > neg_score:
            return 1
        else:
            return 0
    
    def _get_positive_emotion_scores(self, raw_scores):
        positive_emotions = {
            'joy': raw_scores.get('joy', 0),
            'surprise': raw_scores.get('surprise', 0),
        }
        return positive_emotions
    
    def _get_negative_emotion_scores(self, raw_scores):
        negative_emotions = {
            'sadness': raw_scores.get('sadness', 0),
            'anger': raw_scores.get('anger', 0),
            'fear': raw_scores.get('fear', 0),
        }
        
        return negative_emotions
    
    def _calculate_love_score(self, positive_emotions, negative_emotions):
        joy = positive_emotions['joy']
        surprise = positive_emotions['surprise']

        anger = negative_emotions['anger']
        fear = negative_emotions['fear']
        sadness = negative_emotions['sadness']
        
        love = 2*(joy + surprise) - (anger + fear + sadness)
        
        return max(0, love)
    
    
    def analyse_emotion_of_a_sentence(self, sentence: str) -> int:
        self.NRC_model.load_raw_text(sentence)

        scores = self.NRC_model.raw_emotion_scores
        
        positive_score = scores.get('positive', 0)
        positive_emotions = self._get_positive_emotion_scores(scores)
        
        negative_score = scores.get('negative_score', 0)
        negative_emotions = self._get_negative_emotion_scores(scores)
        
        love_score = self._calculate_love_score(positive_emotions, negative_emotions)
        positive_emotions['love'] = love_score
    
        
        emotion_result = None
        if positive_score >= negative_score:
            emotion_result = max(positive_emotions, key=positive_emotions.get)
        
        else:
            emotion_result = max(negative_emotions, key=negative_emotions.get)
            
        return self.label_map[emotion_result]

    
    def analyse_sentiment_for_list_of_sentences(self, sentences: list[str]) -> list[int]:
        sentiment_results = []
        for sentence in sentences:
            result = self.analyse_sentiment_of_a_sentence(sentence)
            sentiment_results.append(result)
        
        return sentiment_results
    
    def analyse_emotion_for_list_of_sentences(self, sentences: list[str]) -> list[int]:
        sentiment_results = []
        for sentence in sentences:
            result = self.analyse_emotion_of_a_sentence(sentence)
            sentiment_results.append(result)
        
        return sentiment_results