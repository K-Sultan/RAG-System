from src.logger import logger


MIN_QUESTION_LENGTH = 5
MIN_WORD_COUNT = 2


def validate_question(question, retrieved_docs):
    """
    Validate the user question before sending it to the LLM.

    Returns:
        (True, None) if valid
        (False, message) if invalid
    """

    cleaned_question = question.strip()

    # Empty
    if not cleaned_question:
        logger.warning("Guardrail blocked empty question.")
        return False, "Please enter a question about the uploaded PDF."

    # Too short
    if len(cleaned_question) < MIN_QUESTION_LENGTH:
        logger.warning(f"Guardrail blocked short question: {question}")
        return False, "Your question is too short. Please ask a clear question."

    # One-word / meaningless
    if len(cleaned_question.split()) < MIN_WORD_COUNT:
        logger.warning(f"Guardrail blocked meaningless question: {question}")
        return False, "Please ask a more meaningful question."

    # 🚫 Removed relevance blocking

    return True, None