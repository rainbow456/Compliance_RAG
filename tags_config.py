"""
标签配置文件
用于给知识库里每一份法规文档打上 场景 / 行业 / 地域 三个维度的标签,
方便检索时按标签精准过滤,而不是在全部文档里盲目搜索。

使用方法:
    每新增一份法规文档到 data/ 目录,就在下面 TAG_CONFIG 字典里加一条对应配置。
    key 必须和文件名完全一致(不含扩展名),比如文件是 data/GDPR摘要.txt,
    这里的 key 就写 "GDPR摘要"。

标签取值建议(不是强制,但建议团队内部统一口径,方便筛选时下拉选项一致):
    scenario(场景): "国内合规" / "出海合规" / "通用"
    industry(行业): "金融" / "医疗" / "汽车" / "互联网" / "跨境电商" / "通用"
    region(地域):   "中国" / "欧盟" / "美国" / "东南亚" / "全球通用"
"""

TAG_CONFIG = {
    # 文件名(不含扩展名): {"scenario": ..., "industry": ..., "region": ...}
    "sample_regulation": {
        "scenario": "国内合规",
        "industry": "通用",
        "region": "中国",
    },
    "中华人民共和国个人信息保护法": {
        "scenario": "国内合规",
        "industry": "通用",
        "region": "中国",
    },
    "中华人民共和国数据安全法": {
        "scenario": "国内合规",
        "industry": "通用",
        "region": "中国",
    },
    "欧盟《通用数据保护条例》": {
        "scenario": "出海合规",
        "industry": "通用",
        "region": "欧盟",
    },
    # 下面是示例,后续新增文档时按这个格式往里加:
    # "金融行业数据出境指引": {"scenario": "出海合规", "industry": "金融", "region": "全球通用"},
}

# 如果某份文档没有在上面配置里找到,会使用这组默认标签,
# 建议尽量给每份文档都手动配置,不要长期依赖默认值,不然过滤形同虚设。
DEFAULT_TAGS = {
    "scenario": "未分类",
    "industry": "未分类",
    "region": "未分类",
}


def get_tags(source_name: str) -> dict:
    """根据文件名(不含扩展名)取出对应的标签,取不到则返回默认标签。"""
    return TAG_CONFIG.get(source_name, DEFAULT_TAGS)
