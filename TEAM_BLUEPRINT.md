# TEAM_BLUEPRINT — Bano Qabil Admissions Team

**Module:** 13 Multi-Agent Systems  
**Chosen option:** B. Bano Qabil admissions team  
**Framework:** LangGraph  
**Pattern:** Router with supervisor review

| Agent | One clear job | Tool / responsibility |
|---|---|---|
| Conversation Router Agent | Identify the message type | Routes the message; no data-writing tool |
| Eligibility Agent | Check stated education against demo criteria | `check_eligibility()` |
| Course Information Agent | Look up a course in the demo catalogue | `find_course_info()` |
| Student Registration Agent | Save an interested student's details after permission and confirmation | `save_interested_student()` → `data/interested_students.json` |
| Complaint Handoff Agent | Record a confirmed complaint for human follow-up | `create_complaint_handoff()` → `data/complaints.json` |
| Supervisor Agent | Review result and enforce human follow-up | No external tool |

## Workflow
START → Conversation Router → one specialist agent → Supervisor → END

## Safety
- Student details are saved only after consent and confirmation.
- Complaints are recorded only after confirmation.
- The system does not make admission decisions.
- Human admissions staff must verify eligibility and handle complaints.
- A four-step execution trace limit is checked.

## Two required test messages
1. "I am interested and want to join." (with consent and confirmed student details)
2. "I have a complaint. I registered but nobody contacted me." (with complaint confirmation)

## Bonus
An Application Checklist Agent provides a general reminder without changing the original team.

## Data note
Course catalogue and eligibility criteria are demonstration placeholders. Replace with verified current Bano Qabil information before any real use. Do not store real student data in an unsecured classroom demo.
