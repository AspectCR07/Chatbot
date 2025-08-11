def analyze_sentiment(text):
    """Analyze the sentiment of the given text using the trained model."""
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)
    return prediction[0]

def chatbot_response(user_input):
    """Generate a response based on the user's sentiment."""
    sentiment = analyze_sentiment(user_input)
    if sentiment == "positive":
        return "I'm glad you're feeling good! How can I assist you further?"
    elif sentiment == "negative":
        return "I'm sorry to hear that. How can I help you improve your mood?"
    else:
        return "Thanks for sharing! What else would you like to talk about?"

# Example interaction
user_input = input("You: ")
response = chatbot_response(user_input)
print("Chatbot:", response)