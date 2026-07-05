"""
Streamlit 界面版问答系统(支持标签过滤 + 多轮对话)
使用方法: streamlit run app.py
前提: 已运行 ingest.py 构建好向量库,并已通过 ollama pull 下载好模型
"""

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

PERSIST_DIR = "chroma_db"
# 改用Ollama托管的embedding模型,不再依赖 torch/sentence-transformers,加载明显更快
EMBEDDING_MODEL = "bge-m3"
OLLAMA_MODEL = "qwen2.5:3b"
TOP_K = 2
MAX_HISTORY_TURNS = 3  # 拼进prompt的历史对话轮数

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


@st.cache_resource
def load_vectorstore():
    """单独缓存向量库连接,以后只改生成模型参数不会触发这部分重新加载。"""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


@st.cache_resource
def load_llm():
    """单独缓存生成模型连接,以后只改向量库/检索逻辑不会触发这部分重新加载。"""
    return OllamaLLM(
        model=OLLAMA_MODEL,
        num_predict=256,
        num_ctx=2048,
        temperature=0.1,
        keep_alive="30m",
    )


def format_context(docs) -> str:
    lines = []
    for doc in docs:
        source = doc.metadata.get("source", "未知来源")
        article = doc.metadata.get("article", "")
        label = f"[{source} {article}]" if article else f"[{source}]"
        lines.append(f"{label} {doc.page_content}")
    return "\n\n".join(lines)


def format_history(history: list) -> str:
    if not history:
        return "(无历史对话,这是第一个问题)"
    recent = history[-MAX_HISTORY_TURNS:]
    lines = [f"用户: {q}\n助手: {a}" for q, a in recent]
    return "\n\n".join(lines)


def build_filter(scenario: str, industry: str, region: str):
    conditions = []
    if scenario and scenario != "全部":
        conditions.append({"scenario": scenario})
    if industry and industry != "全部":
        conditions.append({"industry": industry})
    if region and region != "全部":
        conditions.append({"region": region})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


st.set_page_config(page_title="企业数据安全合规问答系统 (本地版)", layout="centered")
st.title("企业数据安全合规问答系统")
st.caption("本地私有化部署版本 · 所有数据不出本机 · 支持多轮追问")

vectorstore = load_vectorstore()
llm = load_llm()

# 对话历史存在session_state里,页面刷新不丢失,直到手动清空或关闭浏览器标签页
if "history" not in st.session_state:
    st.session_state.history = []

# --- 标签过滤区域 ---
with st.expander("按标签过滤检索范围(可选,不选则搜索全部文档)", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        scenario = st.selectbox("场景", ["全部", "国内合规", "出海合规"])
    with col2:
        industry = st.selectbox("行业", ["全部", "金融", "医疗", "汽车", "互联网", "跨境电商", "通用"])
    with col3:
        region = st.selectbox("地域", ["全部", "中国", "欧盟", "美国", "东南亚", "全球通用"])

metadata_filter = build_filter(scenario, industry, region)

# --- 清空对话按钮 ---
if st.button("清空对话历史,开始新话题"):
    st.session_state.history = []
    st.rerun()

# --- 展示历史对话 ---
for q, a in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)

# --- 输入新问题(用chat_input支持连续追问,类似聊天界面) ---
question = st.chat_input("请输入你的问题,支持追问,例如先问'个人信息出境要什么条件',再追问'金融行业呢'")

if question:
    with st.chat_message("user"):
        st.write(question)

    search_kwargs = {"k": TOP_K}
    if metadata_filter:
        search_kwargs["filter"] = metadata_filter
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    docs = retriever.invoke(question)

    with st.chat_message("assistant"):
        if not docs:
            answer = "当前知识库中没有找到相关条款,建议咨询法务专业人员核实。"
            st.warning(answer)
        else:
            context = format_context(docs)
            history_text = format_history(st.session_state.history)
            prompt = PROMPT_TEMPLATE.format(
                history=history_text, context=context, question=question
            )

            with st.spinner("生成中..."):
                answer = llm.invoke(prompt)
            st.write(answer)

            with st.expander("查看本次回答依据的原始条款"):
                for doc in docs:
                    source = doc.metadata.get("source", "未知来源")
                    article = doc.metadata.get("article", "")
                    st.markdown(f"**{source} {article}**")
                    st.text(doc.page_content)
                    st.divider()

    # 存入历史,支持下一轮追问引用
    st.session_state.history.append((question, answer))
