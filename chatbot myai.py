import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Define chatbot intents, patterns and responses
intents = {
    "greeting": {
        "patterns": ["hello", "hi", "hey", "good morning"],
        "responses": [
            "Hello! How can I help you?",
            "Hi! Welcome to StudyBot."
        ]
    },

    "goodbye": {
        "patterns": ["bye", "goodbye", "see you"],
        "responses": ["Goodbye! Have a nice day."]
    },

    "thanks": {
        "patterns": ["thank you", "thanks"],
        "responses": ["You're welcome!", "Happy to help!"]
    },

    "name": {
        "patterns": ["what is your name", "who are you"],
        "responses": ["I am StudyBot, your AI chatbot."]
    },

    "purpose": {
        "patterns": ["what can you do", "your purpose"],
        "responses": [
            "I can answer basic questions about Python, AI and studies."
        ]
    },

    "python": {
        "patterns": ["what is python", "explain python"],
        "responses": [
            "Python is a simple and powerful programming language."
        ]
    },

    "machine_learning": {
        "patterns": ["what is machine learning", "explain machine learning"],
        "responses": [
            "Machine Learning enables computers to learn patterns from data."
        ]
    },

    "study": {
        "patterns": ["give me study tips", "how to study"],
        "responses": [
            "Create a study timetable, practise regularly and take breaks."
        ]
    },

    "contact": {
        "patterns": ["help me", "i need help"],
        "responses": [
            "Sure! Ask me a question about Python, AI or studies."
        ]
    }
}

# Collect patterns and corresponding intents
all_patterns = []
pattern_intents = []

for intent, data in intents.items():
    for pattern in data["patterns"]:
        all_patterns.append(pattern)
        pattern_intents.append(intent)

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

pattern_vectors = vectorizer.fit_transform(all_patterns)


# Function to generate chatbot responses
def get_response(user_input):

    user_vector = vectorizer.transform([user_input])

    scores = cosine_similarity(
        user_vector,
        pattern_vectors
    )

    best_index = scores.argmax()
    best_score = scores[0][best_index]

    # Similarity threshold
    if best_score >= 0.30:

        intent = pattern_intents[best_index]

        response = random.choice(
            intents[intent]["responses"]
        )

        return response

    return "Sorry, I did not understand. Please try again."


# Main chatbot program
print("=" * 50)
print("       WELCOME TO STUDYBOT AI CHATBOT")
print("=" * 50)
print("Type 'bye' to exit the chatbot.\n")

while True:

    user_input = input("You: ").strip()

    if user_input.lower() in ["bye", "exit", "quit"]:
        print("Bot: Goodbye! Have a nice day.")
        break

    response = get_response(user_input)

    print("Bot:", response)