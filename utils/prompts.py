def generate_roadmap(language: str):
    prompt = f"""
    Create a COMPLETE learning roadmap for {language}.

    Rules:
    - Start from zero
    - End at advanced
    - Divide into phases
    - Keep it practical

    Output clean structured phases with topics.
    """
    return prompt

def generate_lessons(roadmap: str):
    prompt = f"""
    Convert this roadmap into a structured lesson plan.

    Rules:
    - Each lesson builds on previous
    - Keep logical progression
    - Add lesson titles

    Roadmap:
    {roadmap}
    """
    return prompt

def generate_blog(lesson: str):
    prompt = f"""
    Write a full blog post for: {lesson}

    Rules:
    - Explain like beginner
    - Use examples
    - Add exercises
    - Keep it engaging

    Structure:
    1. Intuition
    2. Explanation
    3. Code examples
    4. Mistakes
    5. Exercises
    """
    return prompt