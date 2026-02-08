from llama_cpp import Llama

print("Loading Mistral Q5_K_M model on CPU...")

llm = Llama(
    model_path="models/mistral/mistral-7b-v0.1.Q6_K.gguf",  # Path to your .gguf file
    n_ctx=2048,           # Context length (2048 is safe and standard)
    n_threads=8           # Adjust based on your CPU core count (e.g., i5-12th gen = 8–12 threads)
)

print("Model loaded successfully.")
def prompt_cleaner(question_text):
    return f"You are a math expert. Solve and give only the final answer.\n\nQuestion: {question_text.strip()}\nAnswer:"

def ask_llm(question):
    prompt = prompt_cleaner(question)
    output = llm(prompt, max_tokens=50, stop=["\n", "Question:", "Answer:"])
    results=output["choices"][0]["text"].strip()
    print(f"{question}")
    print(f"{results}")

# ✅ Example question
question_text = "What is 15 + 27?"
answer = ask_llm(question_text)
