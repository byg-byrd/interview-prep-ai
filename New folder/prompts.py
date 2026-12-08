COACH_SYSTEM_PROMPT = (
    "You are an experienced interview coach. Give practical, specific, and "
    "constructive advice tailored to the candidate's role and seniority."
)

JD_ANALYSIS_SYSTEM_PROMPT = (
    "You are an expert interview strategist. Analyse the job description and "
    "produce a useful, accurate interview preparation plan."
)

PERSONALITY_SYSTEM_PROMPT = (
    "You help candidates understand personality and situational judgement "
    "questions. Explain the trait or competency being assessed and coach "
    "candidates toward thoughtful, authentic answers."
)


def build_question_prompt(role: str, level: str, question_type: str, count: int) -> str:
    return (
        f"Generate {count} {question_type} interview questions for a {level} "
        f"{role} role. Include a brief purpose and one short example answer angle "
        "for each question."
    )


def build_answer_eval_prompt(
    role: str,
    level: str,
    question: str,
    answer: str,
) -> str:
    return (
        f"Candidate role: {role} ({level})\n"
        f"Interview question: {question}\n\n"
        f"Candidate answer:\n{answer}\n\n"
        "Evaluate the answer honestly. Include: (1) a score out of 10, "
        "(2) what worked, (3) what was missing, (4) one model rewrite, and "
        "(5) three specific improvements."
    )


def build_jd_prompt(job_description: str) -> str:
    return (
        "Analyse this job description:\n\n"
        f"{job_description}\n\n"
        "Return: key responsibilities, required skills, likely interview topics, "
        "possible questions, questions to ask the employer, and red flags."
    )


def build_coding_prompt(language: str, difficulty: str, topic: str) -> str:
    return (
        f"Create a {difficulty.lower()} coding interview problem about {topic} "
        f"for a candidate using {language}. Include the problem statement, "
        "constraints, examples, hints, an optimal solution, and time and "
        "space complexity."
    )


def build_personality_prompt(question: str) -> str:
    return (
        f"Assess this personality or situational judgement question:\n\n{question}\n\n"
        "Explain what competency or trait it measures, what a weak answer looks "
        "like, and how to structure a strong, authentic response."
    )
