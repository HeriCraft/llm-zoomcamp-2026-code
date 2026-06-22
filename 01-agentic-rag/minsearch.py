import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class Index:
    def __init__(self, text_fields, keyword_fields):
        self.text_fields = text_fields
        self.keyword_fields = keyword_fields
        self.vectorizers = {}
        self.tfidf_matrices = {}
        self.docs = []

    def fit(self, docs):
        self.docs = docs
        df = pd.DataFrame(docs)

        for field in self.text_fields:
            if field in df.columns:
                df[field] = df[field].fillna("")
                vectorizer = TfidfVectorizer(stop_words='english')
                self.tfidf_matrices[field] = vectorizer.fit_transform(df[field])
                self.vectorizers[field] = vectorizer
        return self

    def search(self, query, filter_dict=None, boost_dict=None, num_results=5):
        if not self.docs:
            return []

        df = pd.DataFrame(self.docs)
        
        if filter_dict:
            for field, value in filter_dict.items():
                if field in df.columns:
                    df = df[df[field] == value]
            
            if df.empty:
                return []

        filtered_indices = df.index.tolist()
        scores = {idx: 0.0 for idx in filtered_indices}

        for field in self.text_fields:
            if field in self.vectorizers and field in self.tfidf_matrices:
                vectorizer = self.vectorizers[field]
                tfidf_matrix = self.tfidf_matrices[field]
                
                query_vec = vectorizer.transform([query])
                sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
                
                boost = boost_dict.get(field, 1.0) if boost_dict else 1.0
                
                for idx in filtered_indices:
                    scores[idx] += sim_scores[idx] * boost

        sorted_indices = sorted(scores.keys(), key=lambda idx: scores[idx], reverse=True)
        top_indices = sorted_indices[:num_results]

        results = []
        for idx in top_indices:
            doc_copy = self.docs[idx].copy()
            doc_copy['score'] = scores[idx]
            results.append(doc_copy)

        return results