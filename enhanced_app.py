# enhanced_app.py - UPDATED VERSION
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os
import json

app = Flask(__name__)
CORS(app)

# Sample dataset - in production, this would come from a database
def create_sample_dataset():
    data = [
        {
            "id": 1, 
            "title": "Machine Learning Fundamentals", 
            "desc": "Comprehensive guide to supervised learning, regression, classification algorithms and model evaluation techniques.",
            "category": "Data Science",
            "difficulty": "Beginner",
            "rating": 4.5,
            "duration_hours": 8,
            "tags": "python, scikit-learn, regression, classification"
        },
        {
            "id": 2, 
            "title": "Deep Learning with TensorFlow", 
            "desc": "Hands-on course covering neural networks, convolutional networks, RNNs and transformer architectures.",
            "category": "Deep Learning",
            "difficulty": "Intermediate",
            "rating": 4.7,
            "duration_hours": 15,
            "tags": "tensorflow, keras, neural-networks, cnn, rnn"
        },
        {
            "id": 3, 
            "title": "Italian Pasta Masterclass", 
            "desc": "Learn authentic Italian pasta recipes, sauce techniques, and cooking methods from professional chefs.",
            "category": "Cooking",
            "difficulty": "Beginner",
            "rating": 4.8,
            "duration_hours": 6,
            "tags": "pasta, italian-cuisine, cooking-basics, recipes"
        },
        {
            "id": 4, 
            "title": "Advanced Neural Architectures", 
            "desc": "In-depth exploration of advanced neural network architectures including GANs, VAEs and attention mechanisms.",
            "category": "Deep Learning",
            "difficulty": "Advanced",
            "rating": 4.6,
            "duration_hours": 20,
            "tags": "gan, vae, transformers, attention, advanced-dl"
        },
        {
            "id": 5, 
            "title": "Organic Gardening for Beginners", 
            "desc": "Complete guide to starting your organic garden, soil preparation, planting techniques and pest management.",
            "category": "Gardening",
            "difficulty": "Beginner",
            "rating": 4.4,
            "duration_hours": 10,
            "tags": "organic-gardening, planting, soil, composting"
        },
        {
            "id": 6, 
            "title": "Natural Language Processing Fundamentals", 
            "desc": "Learn text processing, tokenization, word embeddings, and transformer models for NLP applications.",
            "category": "NLP",
            "difficulty": "Intermediate",
            "rating": 4.7,
            "duration_hours": 12,
            "tags": "nlp, tokenization, embeddings, transformers, text-processing"
        },
        {
            "id": 7, 
            "title": "Building AI Chatbots with Python", 
            "desc": "Create intelligent chatbots using NLP techniques, dialog management and integration with messaging platforms.",
            "category": "NLP",
            "difficulty": "Intermediate",
            "rating": 4.3,
            "duration_hours": 8,
            "tags": "chatbots, nlp, python, dialog-systems, ai"
        },
        {
            "id": 8, 
            "title": "Data Visualization with Python", 
            "desc": "Master data visualization using matplotlib, seaborn, plotly and create interactive dashboards.",
            "category": "Data Science",
            "difficulty": "Beginner",
            "rating": 4.5,
            "duration_hours": 7,
            "tags": "matplotlib, seaborn, plotly, visualization, dashboards"
        },
        {
            "id": 9, 
            "title": "Advanced Python Programming", 
            "desc": "Deep dive into advanced Python concepts including decorators, generators, context managers and metaprogramming.",
            "category": "Programming",
            "difficulty": "Advanced",
            "rating": 4.6,
            "duration_hours": 14,
            "tags": "python, advanced, decorators, generators, metaprogramming"
        },
        {
            "id": 10, 
            "title": "Baking Artisan Bread", 
            "desc": "Learn traditional bread baking techniques, sourdough starters, and artisan bread recipes.",
            "category": "Cooking",
            "difficulty": "Intermediate",
            "rating": 4.9,
            "duration_hours": 5,
            "tags": "baking, bread, sourdough, artisan, recipes"
        }
    ]
    return pd.DataFrame(data)

class ProductionRecommender:
    def __init__(self):
        self.df = None
        self.vectorizer = None
        self.similarity_matrix = None
        self.load_or_train_model()
    
    def load_or_train_model(self):
        """Load pre-trained models or train new ones"""
        artifacts_exist = (os.path.exists('artifacts/tfidf_vectorizer.pkl') and 
                          os.path.exists('artifacts/similarity_matrix.pkl') and 
                          os.path.exists('artifacts/items.csv'))
        
        if artifacts_exist:
            try:
                print("🔄 Loading pre-trained models...")
                self.df = pd.read_csv('artifacts/items.csv')
                self.vectorizer = joblib.load('artifacts/tfidf_vectorizer.pkl')
                self.similarity_matrix = joblib.load('artifacts/similarity_matrix.pkl')
                print("✅ Production artifacts loaded successfully")
            except Exception as e:
                print(f"❌ Error loading artifacts: {e}")
                self.train_new_model()
        else:
            print("🔄 Training new model...")
            self.train_new_model()
    
    def train_new_model(self):
        """Train TF-IDF model and compute similarity matrix"""
        self.df = create_sample_dataset()
        
        # Combine text features for better recommendations
        self.df['combined_text'] = (
            self.df['title'] + ' ' + 
            self.df['desc'] + ' ' + 
            self.df['category'] + ' ' + 
            self.df['tags'] + ' ' +
            self.df['difficulty']
        )
        
        # Initialize and fit TF-IDF
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=2000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        tfidf_matrix = self.vectorizer.fit_transform(self.df['combined_text'])
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # Save artifacts for future use
        self.save_artifacts()
        print("✅ New model trained and saved successfully")
    
    def save_artifacts(self):
        """Save model artifacts to disk"""
        os.makedirs('artifacts', exist_ok=True)
        
        self.df.to_csv('artifacts/items.csv', index=False)
        joblib.dump(self.vectorizer, 'artifacts/tfidf_vectorizer.pkl')
        joblib.dump(self.similarity_matrix, 'artifacts/similarity_matrix.pkl')
        
        artifacts_info = {
            'dataset_size': len(self.df),
            'features_count': self.similarity_matrix.shape[1],
            'categories': self.df['category'].unique().tolist(),
            'created_at': pd.Timestamp.now().isoformat()
        }
        
        with open('artifacts/metadata.json', 'w') as f:
            json.dump(artifacts_info, f, indent=2)
    
    def recommend(self, liked_ids, topn=5, diversity=0.3):
        """Enhanced recommendation with diversity penalty"""
        if not liked_ids:
            return []
        
        try:
            # Convert liked IDs to indices
            liked_indices = []
            for item_id in liked_ids:
                if item_id in self.df['id'].values:
                    idx = self.df.index[self.df['id'] == item_id].tolist()[0]
                    liked_indices.append(idx)
            
            if not liked_indices:
                return []
            
            # Create user profile as average of liked items
            user_profile = self.similarity_matrix[liked_indices].mean(axis=0)
            
            # Calculate recommendations with diversity
            recommendations = []
            selected_indices = set()
            
            for idx, score in sorted(enumerate(user_profile), key=lambda x: x[1], reverse=True):
                item_id = self.df.iloc[idx]['id']
                
                # Skip liked items
                if item_id in liked_ids:
                    continue
                
                # Apply diversity penalty
                diversity_score = score
                if selected_indices:
                    max_similarity = max([self.similarity_matrix[idx][sel_idx] for sel_idx in selected_indices])
                    diversity_score = score * (1 - diversity * max_similarity)
                
                # Get item details
                item = self.df.iloc[idx]
                liked_categories = [self.df.iloc[liked_idx]['category'] for liked_idx in liked_indices]
                
                # Create explanation
                if item['category'] in liked_categories:
                    reason = f"Similar {item['category']} content to your interests"
                else:
                    reason = f"New {item['category']} content that matches your profile"
                
                recommendations.append({
                    "id": int(item_id),
                    "title": item['title'],
                    "category": item['category'],
                    "difficulty": item['difficulty'],
                    "rating": float(item['rating']),
                    "duration_hours": int(item['duration_hours']),
                    "score": float(diversity_score),
                    "description": item['desc'],
                    "reason": reason,
                    "tags": item['tags']
                })
                
                selected_indices.add(idx)
                if len(recommendations) >= topn * 2:  # Get extra for diversity filtering
                    break
            
            # Return top recommendations
            final_recs = sorted(recommendations, key=lambda x: x['score'], reverse=True)[:topn]
            return final_recs
            
        except Exception as e:
            print(f"❌ Error in recommendation: {e}")
            return []

# Initialize recommender
recommender = ProductionRecommender()

# ==================== ROUTES ====================

@app.route('/')
def home():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api')
def api_docs():
    """API documentation endpoint"""
    return jsonify({
        "message": "🚀 Enhanced Content-Based Recommender API",
        "version": "2.0.0",
        "endpoints": {
            "GET /": "Web Interface",
            "GET /api": "API Documentation",
            "GET /health": "Health Check",
            "GET /items": "Get all items",
            "POST /recommend": "Get recommendations",
            "GET /stats": "Get system statistics"
        },
        "usage": {
            "POST /recommend": {
                "parameters": {
                    "liked_ids": "List of item IDs user likes",
                    "topn": "Number of recommendations (default: 5)",
                    "diversity": "Diversity penalty 0-1 (default: 0.3)"
                },
                "example": {
                    "liked_ids": [1, 2, 6],
                    "topn": 5,
                    "diversity": 0.3
                }
            }
        }
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy", 
        "message": "Recommender API is running",
        "model_loaded": True,
        "items_count": len(recommender.df)
    })

@app.route('/items', methods=['GET'])
def get_all_items():
    """Get all available items"""
    items = recommender.df.to_dict('records')
    return jsonify({
        "items": items,
        "total": len(items),
        "categories": recommender.df['category'].unique().tolist()
    })

@app.route('/recommend', methods=['POST'])
def get_recommendations():
    """Main recommendation endpoint"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        liked_ids = data.get('liked_ids', [])
        topn = min(data.get('topn', 5), 20)  # Limit to 20 max
        diversity = max(0, min(data.get('diversity', 0.3), 1))  # Clamp between 0-1
        
        if not liked_ids:
            return jsonify({"error": "No liked_ids provided"}), 400
        
        # Validate liked_ids exist
        valid_ids = [id for id in liked_ids if id in recommender.df['id'].values]
        if not valid_ids:
            return jsonify({"error": "No valid item IDs found"}), 400
        
        recommendations = recommender.recommend(valid_ids, topn, diversity)
        
        return jsonify({
            "recommendations": recommendations,
            "count": len(recommendations),
            "parameters": {
                "liked_ids": valid_ids,
                "topn": topn,
                "diversity": diversity
            },
            "metadata": {
                "total_items": len(recommender.df),
                "user_categories": [recommender.df[recommender.df['id'] == id]['category'].iloc[0] for id in valid_ids]
            }
        })
        
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    stats = {
        "total_items": len(recommender.df),
        "categories": recommender.df['category'].value_counts().to_dict(),
        "difficulty_distribution": recommender.df['difficulty'].value_counts().to_dict(),
        "average_rating": float(recommender.df['rating'].mean()),
        "model_features": recommender.similarity_matrix.shape[1]
    }
    return jsonify(stats)

# Serve static files
@app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)

if __name__ == '__main__':
    print("🚀 Starting Enhanced Recommender API...")
    print("📊 Model Information:")
    print(f"   - Items: {len(recommender.df)}")
    print(f"   - Categories: {recommender.df['category'].nunique()}")
    print(f"   - Features: {recommender.similarity_matrix.shape[1]}")
    print("🌐 Web Interface: http://localhost:5000")
    print("📚 API Documentation: http://localhost:5000/api")
    
    app.run(host='0.0.0.0', port=5000, debug=True)