from llama_cpp import Llama

llm = Llama(
    model_path="models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    n_ctx=2048,
    temperature=0.7
)

prompt = "너는 함수다. 다음 문장을 그대로 이어서 말해라: 세상은"

output = llm(
    prompt,
    max_tokens=100,
    stop=["\n"]
)

print("=== OUTPUT ===")
print(output["choices"][0]["text"])
