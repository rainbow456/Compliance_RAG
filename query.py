"""
问答查询脚本(支持标签过滤 + 多轮对话)
功能:检索相关法条 -> 拼接上下文和历史对话 -> 调用本地 Ollama 模型生成回答(带来源引用)

使用前提:
    1. 已运行 ingest.py 构建好向量库
    2. 已通过 Ollama 拉取本地模型,例如:
       ollama pull qwen2.5:3b

使用方法:
    python query.py
    - 开始会先问你要不要按标签过滤(可直接回车跳过,搜索全部文档)
    - 之后可以连续提问,系统会记住最近几轮对话,支持追问
    - 输入 exit 退出,输入 clear 清空对话历史重新开始
"""

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

PERSIST_DIR = "chroma_db"
# 改用Ollama托管的embedding模型,不再依赖 torch/sentence-transformers,加载明显更快
EMBEDDING_MODEL = "bge-m3"
OLLAMA_MODEL = "qwen2.5:3b"
TOP_K = 2
MAX_HISTORY_TURNS = 3  # 拼进prompt的历史对话轮数,太多会拖慢推理速度且容易超出上下文窗口

PROMPT_TEMPLATE = """你是一个企业内部的数据安全与隐私合规咨询助手,你的回答会被开发或法务人员参考。

请严格遵守以下规则:
1. 只根据下面提供的"参考条款"内容回答问题,不要使用你自己的知识库进行补充或猜测。
2. 回答中必须明确指出信息来自哪部法规、第几条,格式例如:"根据《个人信息保护法》第三条..."。
3. 如果参考条款中没有足够信息回答这个问题,必须明确说"当前知识库中没有找到直接相关的条款,建议咨询法务专业人员核实",不要编造答案。
4. 对于涉及是否需要做安全评估、是否合规等高风险判断类问题,在给出参考信息后,务必加上一句"具体是否合规建议由法务部门结合实际情况最终确认"。
5. 回答控制在200字以内,简明扼要。
6. 如果当前问题是对之前对话的追问(比如"那具体金融行业呢"),请结合历史对话理解真实意图再回答。

历史对话:
{history}

参考条款:
{context}

当前问题:{question}

回答:"""


def format_context(docs) -> str:
    lines = []
    for doc in docs:
        source = doc.metadata.get("source", "未知来源")
        article = doc.metadata.get("article", "")
        label = f"[{source} {article}]" if article else f"[{source}]"
        lines.append(f"{label} {doc.page_content}")
    return "\n\n".join(lines)


def format_history(history: list) -> str:
    """把最近几轮对话格式化成文本,供prompt使用。history为空则返回提示语。"""
    if not history:
        return "(无历史对话,这是第一个问题)"
    recent = history[-MAX_HISTORY_TURNS:]
    lines = []
    for q, a in recent:
        lines.append(f"用户: {q}\n助手: {a}")
    return "\n\n".join(lines)


def build_filter(scenario: str, industry: str, region: str) -> dict | None:
    """根据用户输入构建Chroma的metadata过滤条件,全部为空则不过滤。"""
    conditions = []
    if scenario:
        conditions.append({"scenario": scenario})
    if industry:
        conditions.append({"industry": industry})
    if region:
        conditions.append({"region": region})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def main():
    print("正在加载向量数据库和模型,请稍候...")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        num_predict=256,
        num_ctx=2048,
        temperature=0.1,
        keep_alive="30m",
    )

    print(f"准备就绪,当前使用模型: {OLLAMA_MODEL}")
    print("=" * 50)
    print("可选:按标签过滤检索范围(直接回车跳过表示不过滤)")
    scenario = input("场景(如 国内合规/出海合规,留空跳过): ").strip()
    industry = input("行业(如 金融/医疗,留空跳过): ").strip()
    region = input("地域(如 中国/欧盟,留空跳过): ").strip()
    metadata_filter = build_filter(scenario, industry, region)

    search_kwargs = {"k": TOP_K}
    if metadata_filter:
        search_kwargs["filter"] = metadata_filter
        print(f"已启用过滤条件: {metadata_filter}")
    else:
        print("未设置过滤条件,将在全部文档中检索")

    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    print("=" * 50)
    print("输入你的问题(exit 退出 / clear 清空历史重新开始):")
    print("=" * 50)

    history = []  # 保存 (问题, 回答) 元组列表,实现多轮对话

    while True:
        question = input("\n问: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("已退出。")
            break
        if question.lower() == "clear":
            history = []
            print("已清空对话历史,可以开始新的话题。")
            continue
        if not question:
            continue

        docs = retriever.invoke(question)

        if not docs:
            answer = "当前知识库中没有找到相关条款,建议咨询法务专业人员核实。"
            print(f"\n答: {answer}")
            history.append((question, answer))
            continue

        context = format_context(docs)
        history_text = format_history(history)
        prompt = PROMPT_TEMPLATE.format(
            history=history_text, context=context, question=question
        )

        print("\n答: ", end="", flush=True)
        answer = llm.invoke(prompt)
        print(answer)

        # 把这一轮问答存入历史,供后续追问使用
        history.append((question, answer))

        print("\n--- 本次回答依据的检索片段(用于核对) ---")
        for doc in docs:
            source = doc.metadata.get("source", "未知来源")
            article = doc.metadata.get("article", "")
            print(f"  · {source} {article}")


if __name__ == "__main__":
    main()
