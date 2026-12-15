import json
import uuid
import logging
from datetime import datetime
from openai import AsyncOpenAI
from recruiter.core.config import settings

logger = logging.getLogger("interview_engine")

class InterviewSession:
    def __init__(self, session_id: str, candidate_name: str, resume_id: str,
                 level: str, batches: dict, jd_text: str = "",
                 question_type: str = ""):
        self.session_id = session_id
        self.candidate_name = candidate_name
        self.resume_id = resume_id
        self.level = level
        self.jd_text = jd_text
        self.resume_text = ""
        self.batches = batches
        self.max_batch_generated = len(batches)
        self.question_type = question_type
        self.created_at = datetime.now().isoformat()

class InterviewEngine:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def _call_openai_questions(self, jd_text: str, resume_text: str,
                                      level: str, count: int = 5,
                                      avoid_skills: list = None,
                                      question_type: str = "") -> list:
        level_descriptions = {
            "fresher": "Fresher (0-1 years) — focus on fundamentals, academic projects, internships, learning ability, basic problem-solving. Do NOT expect industry experience.",
            "intermediate": "Intermediate (2-4 years) — focus on real projects, debugging, APIs, databases, optimization, practical experience, production scenarios.",
            "expert": "Experienced (5+ years) — focus on architecture, scalability, production issues, system design, leadership, trade-offs, decision-making."
        }
        level_desc = level_descriptions.get(level, level_descriptions["intermediate"])
        avoid_text = ""
        if avoid_skills:
            avoid_text = f"\n\nIMPORTANT: Do NOT generate questions about these already-covered skills/topics: {', '.join(avoid_skills)}. Cover fresh topics from the JD and Resume."
        type_instruction = ""
        source_emphasis = ""

        if question_type == "jd":
            type_instruction = "\n- ONLY generate questions about the Job Description — test the skills, tools, and requirements listed in the JD. Do NOT ask resume-specific questions."
            source_emphasis = "- Base ALL questions on the Job Description — extract skills, tools, technologies, and requirements from the JD and test those specifically\n- Do NOT ask questions based on the candidate's resume content"
        elif question_type == "title":
            type_instruction = "\n- ONLY generate role-specific foundational questions based on the job title"
            source_emphasis = "- Focus on the JOB TITLE/ROLE — test the foundational knowledge expected for someone in this role (e.g., Software Engineer → coding, system design; Nurse → patient care, procedures)\n- Use JD and resume as context, but prioritize what someone in this role MUST know"
        elif question_type == "behaviour":
            type_instruction = "\n- ONLY generate questions of type: \"behavioral\". Do NOT generate any other question types."
            source_emphasis = "- Focus on behavioral questions — teamwork, conflict resolution, leadership, communication, problem-solving, adaptability\n- Use the JD and resume for context but keep questions behavior-focused"
        elif question_type == "technical":
            type_instruction = "\n- ONLY generate questions of type: \"technical\". Do NOT generate any other question types."
            source_emphasis = "- Extract technical skills, tools, programming languages, and technologies from BOTH the JD and the Resume\n- Test hands-on knowledge, real-world usage, and depth of understanding of these technical topics"
        elif question_type == "resume":
            type_instruction = "\n- ONLY generate questions of type: \"resume\" or \"project\". Do NOT generate any other question types."
            source_emphasis = "- Base ALL questions on the CANDIDATE RESUME — their experience, projects, skills, education, certifications\n- Treat JD as secondary context only\n- Do NOT ask JD-specific questions. Every question must come from the resume content"
        else:
            type_instruction = ""
            source_emphasis = "- Mix different question types naturally (technical, behavioral, resume-based, project-based)\n- Extract key skills and topics from BOTH the JD and Resume and test them"

        prompt = f"""You are an expert interviewer. Generate interview questions based on the Job Description and Candidate Resume below.

TODAY'S DATE: {datetime.now().strftime("%B %Y")}

CANDIDATE LEVEL: {level_desc}

Guidelines:
- Questions must match the experience level requested
{source_emphasis}
- Ensure every question maps to a specific skill or topic
- Each question should test a different skill or topic{avoid_text}{type_instruction}

JOB DESCRIPTION:
{jd_text[:4000]}

CANDIDATE RESUME:
{resume_text[:4000]}

Return ONLY a JSON array of question objects with these keys:
- id: unique string like "q1", "q2"
- type: question type ("technical", "behavioral", "project", "resume", "coding", "system_design", "database")
- skill: the primary skill/topic this question targets
- question: the actual interview question text
- difficulty: "easy", "medium", or "hard" relative to the candidate level

Generate exactly {count} relevant questions."""
        try:
            response = await self.client.chat.completions.create(
                model=settings.AI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content
            data = json.loads(content)
            questions = data if isinstance(data, list) else data.get("questions", [])
            for q in questions:
                if "id" not in q:
                    q["id"] = f"q{uuid.uuid4().hex[:4]}"
                q.setdefault("answer", None)
                q.setdefault("follow_ups", [])
            return questions[:count]
        except Exception as e:
            logger.error(f"OpenAI question generation failed: {e}")
            raise

    async def create_session(self, jd_text: str, resume_text: str,
                              level: str, candidate_name: str = "Candidate",
                              question_type: str = "") -> InterviewSession:
        logger.info(f"Creating session for {candidate_name}, level={level}")
        session_id = str(uuid.uuid4())
        return InterviewSession(
            session_id=session_id,
            candidate_name=candidate_name,
            resume_id="",
            level=level,
            batches={},
            jd_text=jd_text,
            question_type=question_type
        )

    async def get_batch(self, session: InterviewSession, resume_text: str, batch_num: int, question_type: str = "") -> list:
        if batch_num in session.batches:
            return session.batches[batch_num]
        already_used_skills = []
        for b in session.batches.values():
            for q in b:
                if q.get("skill"):
                    already_used_skills.append(q["skill"])
        new_questions = await self._call_openai_questions(
            session.jd_text, resume_text, session.level,
            count=5, avoid_skills=already_used_skills,
            question_type=question_type
        )
        for q in new_questions:
            q["batch"] = batch_num
        session.batches[batch_num] = new_questions
        session.max_batch_generated = max(session.max_batch_generated, batch_num)
        return new_questions

    async def generate_answer(self, question: dict, resume_text: str, jd_text: str) -> str:
        prompt = f"""You are a senior interview coach. Provide a detailed, practical answer to this interview question.

QUESTION: {question.get("question")}
SKILL/TOPIC: {question.get("skill")}
QUESTION TYPE: {question.get("type")}
DIFFICULTY: {question.get("difficulty")}

CANDIDATE RESUME (for context on their actual experience):
{resume_text[:3000]}

JOB DESCRIPTION (for role context):
{jd_text[:2000]}

Provide a model answer that:
1. Is practical and realistic (not textbook)
2. Includes code examples if technical
3. References real-world scenarios
4. Matches the question difficulty level
5. Is structured but conversational

Keep the answer concise but comprehensive (2-4 paragraphs). If the question expects code, include a short code example.

Return ONLY a JSON object with the key "answer" containing the model answer."""
        try:
            response = await self.client.chat.completions.create(
                model=settings.AI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                response_format={"type": "json_object"}
            )
            data = json.loads(response.choices[0].message.content)
            return data.get("answer", data.get("content", data.get("text", "")))
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return "Unable to generate answer at this time."

interview_engine = InterviewEngine()
