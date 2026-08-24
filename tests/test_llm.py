from langchain_openai import ChatOpenAI
from src.config import OPENAI_API_KEY, OPENAI_BASE_URL, MODEL_NAME


def run_prompt(prompt):
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        temperature=0.3,
    )
    response = llm.invoke(prompt)
    return response.content


def main():
    prompt = (
        "请用 JSON 格式输出以下遥感分析结果的结构化数据："
        "本期监测区域 NDVI 均值为 -0.2，当前水体面积为 3.5 km²，"
        "较上月减少 0.3 km²。"
    )
    print(run_prompt(prompt))


if __name__ == "__main__":
    main()
