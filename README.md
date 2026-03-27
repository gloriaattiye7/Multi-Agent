# 🧠 A Multi-Agent System for Customer Support

## Overview

This project implements a **multi-agent customer support simulation** designed to demonstrate how multiple specialized agents can collaborate to handle real-world customer inquiries.

The system models a realistic support workflow where:
- Simple questions are resolved automatically
- Complex technical issues are handled by specialists
- Critical or sensitive cases are escalated to a human agent

The goal is to showcase **agent coordination, routing logic, escalation decisions, and resolution tracking** in a way that mirrors real customer support systems used in industry.

---

## 🎯 What the Project Does

Given a customer query, the system:

1. Analyzes and categorizes the inquiry  
2. Routes it to the most appropriate agent  
3. Resolves the issue automatically when possible  
4. Escalates only when truly necessary  
5. Produces a final customer-facing response  
6. Logs the full conversation and resolution outcome  

The system is designed to handle **5–10 realistic support scenarios**, such as:
- Password resets and billing questions
- API and technical errors
- Security or legal escalation cases

---

## 🤖 Agents in the System

The system consists of **four collaborating agents**, each with a clearly defined role.

### 1️⃣ Triage Agent
- Analyzes the incoming customer query  
- Identifies issue category (billing, technical, account, general)  
- Determines urgency and sentiment  
- Decides initial routing:
  - Knowledge Base
  - Specialist
  - Human escalation  

### 2️⃣ Knowledge Base Agent
- Searches internal documentation and FAQs using a vector store  
- Generates structured answers with sources and confidence scores  
- Resolves common questions without human involvement  
- Acts as the primary automation layer for FAQs  

### 3️⃣ Specialist Agent
- Handles complex or technical issues  
- Produces diagnostic reasoning and mitigation steps  
- Resolves or mitigates issues when possible  
- Escalates to human support only for:
  - Security incidents  
  - Legal concerns  
  - Unresolvable technical failures  

### 4️⃣ Follow-up Agent
- Generates the final customer-facing response  
- Adapts tone based on customer sentiment  
- Confirms resolution, mitigation, or escalation  
- Acts as the terminal step for resolved conversations  

---

## 🔄 Conversation Flow

A typical conversation follows one of these paths:

### ✅ FAQ / Simple Inquiry


Customer → Triage → Knowledge Base → Follow-up → END


### ⚙️ Technical Issue


Customer → Triage → Specialist → Follow-up → END


### 🚨 Critical / Legal / Security Issue


Customer → Triage → Human Escalation


Each conversation has a **clear terminal outcome**:
- `resolved`
- `mitigated`
- `escalated`

---

## 📊 Metrics & Evaluation

The system tracks and reports metrics such as:
- Resolution rate  
- Escalation rate  
- Average number of agent handoffs  
- Knowledge Base confidence on resolved cases  

Conversation transcripts are saved for inspection, making it easy to analyze agent behavior and decision quality.

---

```
src/
├── agents/              # Agent implementations
├── orchestration/       # State, routing, workflow graph
├── contracts/           # Agent output schemas
├── monitoring/          # Tracing and logging
├── evals/               # MLflow evaluation logic
├── utils/               # Shared utilities
logs/
├── transcripts/         # Conversation logs
tests/                   # Validation and workflow tests
```

## 📈 MLflow – Multi-Agent Evaluation

MLflow is used to evaluate and compare the performance of the multi-agent system.

It logs:
- **Metrics**
  - Resolution rate  
  - Escalation rate  
  - Latency  
- **Comparisons**
  - Golden test cases vs unseen queries  
- **Artifacts**
  - Per-query routing and resolution outcomes  
- Check the run_mlflow.py FILE to run the mlflow.

Run evaluation with:
```bash
python Demo_cli.py

### You can also run for UI
```bash
docker compose up
```


## .Env
- GOOGLE_API_KEY=
- CHAT_MODEL=gemini-2.5-flash
- EMBEDDING_MODEL=models/embedding-001
- LANGSMITH_API_KEY=
- LANGSMITH_PROJECT=customer-support-multi-agent
- LANGSMITH_TRACING=true
- ENVIRONMENT=development
- LOG_LEVEL=INFO