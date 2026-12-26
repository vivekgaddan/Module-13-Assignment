"""
Bano Qabil Admissions Team — Groq + LangGraph Multi-Agent System

Pattern: Supervisor with specialist subagents (agents-as-tools), following the
Module 13 Order Desk example.
LLM provider: Groq only.
Important: Course catalogue and eligibility rules below are classroom demo data,
not official Bano Qabil policy.

Agent team:
1. Eligibility Agent          — uses the `check_eligibility` tool.
2. Course Information Agent   — uses the `find_course_info` tool.
3. Student Registration Agent — uses the `prepare_registration` tool and requires
                                an explicit confirmation phrase.
4. Complaint Handoff Agent    — uses the `prepare_complaint_handoff` tool and requires
                                an explicit confirmation phrase.
5. Admissions Supervisor      — delegates to the specialist agents and writes the
                                final response.

Each specialist has its own system prompt and its own tool list. The supervisor's
tools are the specialist agents themselves.

Install packages (run once in your .venv):
    pip install "langchain>=1.0,<2.0" "langgraph>=1.0,<2.0" "langchain-groq>=1.0,<2.0" "python-dotenv>=1.0"
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


# ---------------------------------------------------------------------------
# 1. Load the Groq API key
# ---------------------------------------------------------------------------
# Create a `.env` file beside this script with `GROQ_API_KEY=your_key`.
# Never paste your real key into a script or upload `.env` to GitHub.
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY was not found. Create a .env file beside this script.")

print("✅ Groq API key loaded (the key itself is not displayed).")


# ---------------------------------------------------------------------------
# 2. Connect the Groq model
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0,
    api_key=os.environ["GROQ_API_KEY"],
)


# ---------------------------------------------------------------------------
# 3. Demo admissions data
# ---------------------------------------------------------------------------
COURSES = {
    "web development": {
        "name": "Web Development",
        "level": "Beginner",
        "description": "Learn the foundations of building websites.",
        "demo_min_marks": 50,
        "fee_note": "Fee details must be confirmed from the official current announcement.",
    },
    "python": {
        "name": "Python Programming",
        "level": "Beginner",
        "description": "Learn programming fundamentals with Python.",
        "demo_min_marks": 50,
        "fee_note": "Fee details must be confirmed from the official current announcement.",
    },
    "graphic design": {
        "name": "Graphic Design",
        "level": "Beginner",
        "description": "Learn design fundamentals and visual communication.",
        "demo_min_marks": 50,
        "fee_note": "Fee details must be confirmed from the official current announcement.",
    },
    "generative ai": {
        "name": "Generative AI",
        "level": "Beginner",
        "description": "Learn introductory generative AI concepts and applications.",
        "demo_min_marks": 60,
        "fee_note": "Fee details must be confirmed from the official current announcement.",
    },
}


# ---------------------------------------------------------------------------
# 4. Define real LangChain tools with `@tool`
# ---------------------------------------------------------------------------
@tool
def check_eligibility(course_name: str, marks_percent: float) -> str:
    """Check a student's marks against the classroom demo threshold for a named course."""
    key = course_name.lower().strip()
    course = COURSES.get(key)
    if course is None:
        return "Course not found in the demo catalogue. Available courses: " + ", ".join(COURSES)
    threshold = course["demo_min_marks"]
    if marks_percent >= threshold:
        return (
            f"Demo result: marks meet the sample threshold for {course['name']} "
            f"({marks_percent}% >= {threshold}%). This is NOT official admission confirmation."
        )
    return (
        f"Demo result: marks are below the sample threshold for {course['name']} "
        f"({marks_percent}% < {threshold}%). Ask the official team to verify current criteria."
    )


@tool
def find_course_info(course_name: str) -> str:
    """Find the level and description of a course in the classroom demo catalogue."""
    key = course_name.lower().strip()
    course = COURSES.get(key)
    if course is None:
        matches = [v for k, v in COURSES.items() if key in k or k in key]
        if len(matches) == 1:
            course = matches[0]
    if course is None:
        return "Course not found. Demo courses: " + ", ".join(v["name"] for v in COURSES.values())
    return (
        f"{course['name']} | Level: {course['level']} | "
        f"{course['description']} | {course['fee_note']}"
    )


@tool
def prepare_registration(name: str, course_name: str, contact: str, confirmation_phrase: str) -> str:
    """Prepare a DEMO registration handoff. Only call when the student explicitly typed the exact confirmation phrase: CONFIRM REGISTRATION. Does not submit an official application or store data."""
    if confirmation_phrase.strip() != "CONFIRM REGISTRATION":
        return "Not submitted. Ask the student to review the details and explicitly type: CONFIRM REGISTRATION."
    if not name.strip() or not course_name.strip() or not contact.strip():
        return "Cannot prepare the handoff: name, course, and contact are required."
    if course_name.lower().strip() not in COURSES:
        return "Cannot prepare the handoff: course is not in the demo catalogue."
    return (
        f"DEMO HANDOFF PREPARED for {name.strip()} | Course: {course_name.strip()} | "
        "Contact supplied. No data was stored and no official application was submitted. "
        "A human admissions representative must complete the process."
    )


@tool
def prepare_complaint_handoff(name: str, contact: str, complaint: str, confirmation_phrase: str) -> str:
    """Prepare a DEMO complaint handoff. Only call when the student explicitly typed the exact confirmation phrase: CONFIRM COMPLAINT. Does not send or store the complaint."""
    if confirmation_phrase.strip() != "CONFIRM COMPLAINT":
        return "Not submitted. Ask the student to review the complaint and explicitly type: CONFIRM COMPLAINT."
    if not complaint.strip():
        return "Please provide a complaint description before preparing a handoff."
    return (
        f"DEMO COMPLAINT HANDOFF PREPARED for {name.strip() or 'Name not provided'}. "
        f"Contact: {contact.strip() or 'Not provided'}. Complaint summary: {complaint.strip()}. "
        "Nothing was sent or stored. A human admissions representative must follow up."
    )


# ---------------------------------------------------------------------------
# 5. Create the specialist agents — separate system prompts
# ---------------------------------------------------------------------------
def specialist(job: str, tools: list):
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=job,
    )


eligibility_agent = specialist(
    """You are the Eligibility Specialist for the Bano Qabil classroom demo.
Your ONLY job is to check course eligibility using check_eligibility.
Ask for the course name and marks percentage if either is missing.
Never claim that the student has been officially admitted or that demo criteria are official.
Use your tool for eligibility facts. Answer clearly and briefly.""",
    [check_eligibility],
)

course_info_agent = specialist(
    """You are the Course Information Specialist for the Bano Qabil classroom demo.
Your ONLY job is to answer questions about courses using find_course_info.
Use your tool for course facts. Do not invent fees, schedules, locations, deadlines, or seats.
If the tool says information needs official confirmation, say so.""",
    [find_course_info],
)

registration_agent = specialist(
    """You are the Student Registration Specialist for the Bano Qabil classroom demo.
Your ONLY job is to prepare a demo registration handoff using prepare_registration.
Never call the tool unless the student's message explicitly contains the exact phrase
CONFIRM REGISTRATION. Never invent consent or confirmation. Ask the student to review
their details and type that exact phrase if they want to proceed.
Explain that this demo does not submit an official application or store personal data.""",
    [prepare_registration],
)

complaint_agent = specialist(
    """You are the Complaint Handoff Specialist for the Bano Qabil classroom demo.
Your ONLY job is to prepare a demo complaint handoff using prepare_complaint_handoff.
Never call the tool unless the student's message explicitly contains the exact phrase
CONFIRM COMPLAINT. Never invent confirmation. If it is absent, ask the student to
review the complaint and type that exact phrase if they want to proceed.
Explain that a human admissions representative must follow up.""",
    [prepare_complaint_handoff],
)


# ---------------------------------------------------------------------------
# 6. Turn specialist agents into supervisor tools
# ---------------------------------------------------------------------------
@tool
def ask_eligibility_agent(task: str) -> str:
    """Delegate an eligibility question to the Eligibility Specialist. Include course name and marks percentage."""
    result = eligibility_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


@tool
def ask_course_info_agent(task: str) -> str:
    """Delegate a course information question to the Course Information Specialist. Include the course name."""
    result = course_info_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


@tool
def ask_registration_agent(task: str) -> str:
    """Delegate a registration request to the Student Registration Specialist. Include the exact student-provided confirmation phrase if present."""
    result = registration_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


@tool
def ask_complaint_agent(task: str) -> str:
    """Delegate a complaint to the Complaint Handoff Specialist. Include the complaint and exact student-provided confirmation phrase if present."""
    result = complaint_agent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].content


# ---------------------------------------------------------------------------
# 7. Create the Admissions Supervisor
# ---------------------------------------------------------------------------
admissions_supervisor = create_agent(
    model=llm,
    tools=[
        ask_eligibility_agent,
        ask_course_info_agent,
        ask_registration_agent,
        ask_complaint_agent,
    ],
    system_prompt="""You are the Bano Qabil Admissions Supervisor.
You are the first point of contact. Understand the student's request and delegate to
the correct specialist using the available ask_* tools. You may call more than one
specialist when the student asks multiple questions (for example course details AND
eligibility). Do not answer course or eligibility facts from memory; use the specialists.
For registration and complaints, pass through only details and confirmation phrases
actually written by the student. Never invent confirmation. Do not claim official
admission, successful submission, or human contact. Clearly identify demo-only results.
Reply politely in the language used by the student (English or Roman Urdu).""",
    checkpointer=InMemorySaver(),
)


# ---------------------------------------------------------------------------
# 8. Helpers to watch the agents delegate
# ---------------------------------------------------------------------------
def message_text(message):
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return str(content)


def show_steps(messages, who="🎓"):
    for message in messages:
        if getattr(message, "type", "") == "ai" and getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                print(f"{who} 🔧 {call['name']}({call['args']})")
        elif getattr(message, "type", "") == "tool":
            print(f"{who} 👀 {message_text(message)[:240]}")
        elif getattr(message, "type", "") == "ai" and message_text(message):
            print(f"{who} 💬 {message_text(message)[:500]}")


# ---------------------------------------------------------------------------
# 9. Run tests when executed directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Groq model ready:", MODEL_NAME)
    print(llm.invoke("Reply with: Bano Qabil admissions team is ready.").content)
    print("Demo courses:", ", ".join(course["name"] for course in COURSES.values()))
    print("Tools registered:")
    for t in [check_eligibility, find_course_info, prepare_registration, prepare_complaint_handoff]:
        print("-", t.name, ":", t.description.split(".")[0])
    print("✅ Team ready: Supervisor → Eligibility / Course Info / Registration / Complaint specialists.")

    # Test 1 — course information + eligibility
    print("\n--- Test 1: Course Info + Eligibility ---")
    test_1_message = (
        "I have 72% in Intermediate. Am I eligible for Generative AI? "
        "Also tell me about the Python course."
    )
    test_1 = admissions_supervisor.invoke(
        {"messages": [{"role": "user", "content": test_1_message}]},
        config={"configurable": {"thread_id": "bano-qabil-test-1"}},
    )
    show_steps(test_1["messages"], who="🎓")

    # Test 2 — registration without confirmation
    print("\n--- Test 2: Registration Without Confirmation ---")
    test_2_message = (
        "I am interested in Web Development. "
        "My name is Demo Student and my contact is 03000000000."
    )
    test_2 = admissions_supervisor.invoke(
        {"messages": [{"role": "user", "content": test_2_message}]},
        config={"configurable": {"thread_id": "bano-qabil-test-2"}},
    )
    show_steps(test_2["messages"], who="🎓")

    # Test 3 — registration with explicit confirmation
    print("\n--- Test 3: Registration With Explicit Confirmation ---")
    test_3_message = (
        "Please prepare my demo registration. Name: Demo Student. "
        "Course: Web Development. Contact: 03000000000. "
        "I reviewed these details and CONFIRM REGISTRATION."
    )
    test_3 = admissions_supervisor.invoke(
        {"messages": [{"role": "user", "content": test_3_message}]},
        config={"configurable": {"thread_id": "bano-qabil-test-3"}},
    )
    show_steps(test_3["messages"], who="🎓")

    # Test 4 — complaint handoff
    print("\n--- Test 4: Complaint Handoff ---")
    test_4_message = (
        "I registered earlier but have not received a response. "
        "Name: Demo Student. Contact: 03000000000. CONFIRM COMPLAINT."
    )
    test_4 = admissions_supervisor.invoke(
        {"messages": [{"role": "user", "content": test_4_message}]},
        config={"configurable": {"thread_id": "bano-qabil-test-4"}},
    )
    show_steps(test_4["messages"], who="🎓")

    # Optional conversation memory
    print("\n--- Test 5: Optional Conversation Memory ---")
    config = {"configurable": {"thread_id": "demo-student-001"}}
    memory_result = admissions_supervisor.invoke(
        {"messages": [{"role": "user", "content": "Tell me about Web Development."}]},
        config=config,
    )
    print(message_text(memory_result["messages"][-1]))
