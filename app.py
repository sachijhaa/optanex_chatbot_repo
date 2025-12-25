# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch

# ------------------------------
# Import other packages/functions
# ------------------------------
from transformers import AutoModelForCausalLM, AutoTokenizer
# Your other helper imports: detect_language, normalize_query, retrieve_chunks, etc.

# ------------------------------
# Load model + tokenizer
# ------------------------------
model_name = "sachijha/mistral-chatbot"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()


# ------------------------------
# Your chatbot function
# ------------------------------
def optanex_chatbot(question):
    if not question.strip():
        return "Hello, I'm Iris. How can I help you?"

    lang = detect_language(question)
    question_norm = normalize_query(question)
    context = clean_context(retrieve_chunks(question_norm))

    if not context:
        return outside_scope_reply(lang)

    prompt = build_prompt(question_norm, context, "en")

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    answer = extract_answer(decoded)
    answer = clean_final_answer(answer)

    return translate_output(answer, lang)

# ------------------------------
# FastAPI setup
# ------------------------------
app = FastAPI(title="Optanex Chatbot API")

class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        answer = optanex_chatbot(req.question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}
