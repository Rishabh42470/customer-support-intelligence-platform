from src.priority import predict_ticket_priority

def analyze_support_request(message, intent_model, sentiment_model, rag_model):
    intent = intent_model.predict(message)
    sentiment = sentiment_model.analyze(message)
    customer = {"customer_message": message, "intent": intent["predicted_intent"], "sentiment": sentiment["sentiment"], "sentiment_score": sentiment["sentiment_score"], "routing_status": intent["routing_status"]}
    priority = predict_ticket_priority(customer)
    rag = rag_model.answer(message)
    return {**customer, **priority, "top_3_predictions": intent["top_3_predictions"], "top_score": intent["top_score"], "top_two_margin": intent["top_two_margin"], "support_answer": rag["answer"], "knowledge_sources": rag["sources"]}
