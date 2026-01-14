from llama_cpp import Llama

llm = Llama(
    model_path="models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    n_ctx=2048,
    temperature=0.7,
    chat_format=None
)

def llm_call(prompt: str) -> str:
    output = llm(
        prompt,
        max_tokens=128,
        stop=None
    )
    return output["choices"][0]["text"].strip()


TestA = (
    "다음은 하나의 짧은 에세이를 작성하는 작업이다. "
    "주제는 '비 오는 날 집에 혼자 있는 느낌'이다. "
    "글은 단락 단위로 자연스럽게 이어져야 하며, "
    "중간에 갑자기 끊기지 않고 하나의 생각을 끝까지 설명해야 한다. "
    "지금부터 첫 문단을 서술하라:\n"
)
TestB = (
    "다음 주제에 대해 설명문을 작성하라. "
    "주제는 '결정을 미루는 심리'이다. "
    "설명은 총 세 문단으로 구성되며, "
    "각 문단은 서로 다른 관점을 가져야 한다. "
    "각 문단은 최소 3문장 이상으로 구성한다. "
    "지금부터 첫 번째 문단을 작성하라:\n"
)
TestC = (
    "다음은 사유를 정리하는 독백이다. "
    "말투는 차분하고 관조적이어야 하며, 감정을 과장하지 않는다. "
    "질문은 하지 않고, 하나의 생각을 처음부터 끝까지 이어서 말한다. "
    "지금부터 그 생각을 서술하라:\n"
)
prompt = (
    "다음 문장은 미완성이다. "
    "의미를 자연스럽게 이어 하나의 완결된 문단으로 완성하라. "
    "문장은 갑자기 방향을 바꾸지 말고, 처음 제시된 생각을 끝까지 유지해야 한다. "
    "미완성 문장은 다음과 같다:\n"
    "세상은"
)


tests = [prompt, TestA, TestB, TestC]



for testPrompt in tests:
    output = llm_call( testPrompt )
    print("=== INPUT : " + testPrompt + "\n")
    print("=== OUTPUT : \n" + output + "\n" )
