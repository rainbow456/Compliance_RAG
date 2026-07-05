"""
文档摄取脚本
功能:读取 data/ 目录下的法规文档 -> 按条款切分 -> 打标签 -> 向量化 -> 存入本地 Chroma 数据库

使用方法:
    python ingest.py

说明:
    - 把你自己的法规文档(.txt 或 .md 格式)放入 data/ 目录,一份文件一部法规,
      文件名建议直接用法规名称,例如 "个人信息保护法.txt",这样后续引用来源时更清晰。
    - 切分逻辑按"第X条"这种条款标记切分,避免把一条法条从中间切断。
      如果你的文档不是这种条款格式,会自动退化为按段落切分。
    - 每份文档会自动打上"场景/行业/地域"三个标签(在 tags_config.py 里配置),
      没配置的文档会打上"未分类"标签,建议尽快去 tags_config.py 补上真实标签。
"""

import re
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain.docstore.document import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from tags_config import get_tags

DATA_DIR = "data"
PERSIST_DIR = "chroma_db"
# 改用Ollama托管的embedding模型(需要先 ollama pull bge-m3),
# 不再依赖 torch/sentence-transformers,加载速度快很多,且和生成模型共用同一个常驻服务
EMBEDDING_MODEL = "bge-m3"

# 匹配"第X条"这种条款标记(支持中文数字和阿拉伯数字)
ARTICLE_PATTERN = re.compile(r"(第[0-9一二三四五六七八九十百]+条)")


def split_by_article(text: str, source_name: str, tags: dict) -> list[Document]:
    """按法条条款切分文本,保留条款号和场景/行业/地域标签作为元数据。"""
    parts = ARTICLE_PATTERN.split(text)

    docs = []
    if len(parts) <= 1:
        # 没有匹配到条款标记,退化为按空行分段
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for para in paragraphs:
            metadata = {"source": source_name, **tags}
            docs.append(Document(page_content=para, metadata=metadata))
        return docs

    i = 1
    while i < len(parts) - 1:
        article_no = parts[i].strip()
        content = parts[i + 1].strip()
        if content:
            metadata = {"source": source_name, "article": article_no, **tags}
            docs.append(
                Document(
                    page_content=f"{article_no} {content}",
                    metadata=metadata,
                )
            )
        i += 2
    return docs


def load_all_documents() -> list[Document]:
    all_docs = []
    data_path = Path(DATA_DIR)
    files = list(data_path.glob("*.txt")) + list(data_path.glob("*.md"))

    if not files:
        print(f"警告: {DATA_DIR}/ 目录下没有找到 .txt 或 .md 文件")
        return all_docs

    for file_path in files:
        source_name = file_path.stem  # 文件名(不含扩展名)作为法规名称
        tags = get_tags(source_name)

        print(f"正在加载: {file_path.name}  标签: {tags}")
        if tags == {"scenario": "未分类", "industry": "未分类", "region": "未分类"}:
            print(f"  ⚠ 提示: 未在 tags_config.py 中找到 '{source_name}' 的标签配置,建议补上")

        loader = TextLoader(str(file_path), encoding="utf-8")
        raw_docs = loader.load()
        full_text = raw_docs[0].page_content
        docs = split_by_article(full_text, source_name, tags)
        print(f"  -> 切分出 {len(docs)} 个条款片段")
        all_docs.extend(docs)

    return all_docs


def main():
    print("=" * 50)
    print("开始摄取文档并构建向量库")
    print("=" * 50)

    documents = load_all_documents()
    if not documents:
        print("没有可用文档,请先在 data/ 目录放入法规文件后重试。")
        return

    print(f"\n共加载 {len(documents)} 个文档片段,开始向量化...")
    print(f"使用 embedding 模型: {EMBEDDING_MODEL} (需要已通过 ollama pull {EMBEDDING_MODEL} 下载好)")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # 先创建/打开向量库(不需要文档也能创建),再分批add,避免"第一批就失败"导致后续无法继续的问题
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    # 分批向量化,避免一次性把几百个文档片段打包发给Ollama导致请求过大/超时/崩溃
    # 数据量大了之后(几百到上千条)一次性embed很容易触发服务端错误,分批更稳妥
    BATCH_SIZE = 16
    total = len(documents)
    success_count = 0
    failed_batches = []

    for i in range(0, total, BATCH_SIZE):
        batch = documents[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  正在向量化第 {batch_num}/{total_batches} 批 (第 {i+1}-{min(i+BATCH_SIZE, total)} 条 / 共{total}条)...")

        try:
            vectorstore.add_documents(batch)
            success_count += len(batch)
        except Exception as e:
            print(f"  ✗ 第 {batch_num} 批失败: {e}")
            failed_batches.append((batch_num, i + 1, min(i + BATCH_SIZE, total)))
            continue

    print(f"\n完成!向量数据库已保存到 ./{PERSIST_DIR}/")
    print(f"成功存入 {success_count}/{total} 条法规片段")
    if failed_batches:
        print(f"\n⚠ 有 {len(failed_batches)} 批处理失败,涉及以下条款范围,建议单独排查:")
        for batch_num, start, end in failed_batches:
            print(f"  - 第{batch_num}批 (第{start}-{end}条)")
    print("可以运行 query.py 或 app.py 开始提问了。")


if __name__ == "__main__":
    main()
