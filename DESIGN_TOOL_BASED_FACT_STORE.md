# 工具化外部事实存储 — 架构设计

## 核心思想

当前架构：文档 → 切块 → 检索 → 整块文本塞进 Prompt → 模型推理
                          ↑ 问题：大量无关文本消耗 Token，关键信息被稀释

目标架构：文档 → 结构化提取 → 事实存储(Compact) → 工具查询 → 精准事实 → Prompt
                          ↑ 按需取用，Token 压缩 5-10 倍，信息密度提升

## 一、事实存储结构

### 1.1 五个领域的事实 Schema

```python
# === 金融合同 (债券募集说明书) ===
ContractFacts = {
    "doc_id": "text01",
    "issuer": {
        "name": "广东省广晟控股集团有限公司",
        "address": "广东省广州市天河区珠江新城...",
        "legal_representative": "XXX",
        "credit_rating": "AAA",
        "rating_outlook": "稳定",
    },
    "bond_terms": {
        "issue_size": "不超过10亿元",
        "issue_size_value": 1_000_000_000,  # 标准化数值(元)
        "term": "5年",
        "coupon_rate": None,  # 待确定
        "issue_date": "2026-04-21",
    },
    "intermediaries": {
        "lead_underwriter": ["中信证券股份有限公司"],
        "trustee": ["XXX"],
        "rating_agency": ["XXX"],
        "law_firm": ["XXX"],
        "accounting_firm": ["XXX"],
    },
    "guarantee": {
        "type": "连带责任保证",  # or None
        "guarantor": "XXX",
        "scope": "本金+利息+违约金...",
    },
    "special_clauses": ["回售条款", "赎回条款", "调整票面利率"],
    "key_amounts": [
        {"label": "发行规模", "value": 1_000_000_000, "unit": "元", "source": "第1章"},
        {"label": "总资产", "value": 50_000_000_000, "unit": "元", "source": "第5章/财务数据"},
    ],
}

# === 财务报告 (年报) ===
ReportFacts = {
    "doc_id": "annual_byd_2024_report",
    "company": "比亚迪股份有限公司",
    "fiscal_year": 2024,
    "metrics": {
        "营业收入": {"value": 777_100_000_000, "unit": "元", "yoy_growth": 0.291},
        "营业成本": {"value": 623_400_000_000, "unit": "元"},
        "净利润": {"value": 40_250_000_000, "unit": "元", "yoy_growth": 0.340},
        "总资产": {"value": 783_400_000_000, "unit": "元"},
        "净资产": {"value": 198_700_000_000, "unit": "元"},
        "资产负债率": {"value": 0.746, "unit": "%"},
        "研发投入": {"value": 54_200_000_000, "unit": "元", "ratio_to_revenue": 0.0698},
    },
    "audit_opinion": "标准无保留意见",
    "accounting_firm": "XXX会计师事务所",
}

# === 保险条款 ===
InsuranceFacts = {
    "doc_id": "1",
    "product_name": "平安产险食品安全责任保险（2021版）",
    "company": "平安财产保险",
    "coverage": {
        "insured_event": "食品生产经营者因食品安全问题导致第三者人身伤亡/财产损失",
        "coverage_items": ["医疗费用", "残疾赔偿", "死亡赔偿", "财产损失"],
        "max_payout": None,  # 按条款约定
    },
    "exclusions": [
        "投保人/被保险人故意行为",
        "战争、军事冲突",
        "核辐射、核污染",
    ],
    "waiting_period": "无等待期（责任险）",
    "premium_factors": ["营业额", "风险等级", "免赔额"],
    "key_amounts": [],
}

# === 监管法规 ===
RegulationFacts = {
    "doc_id": "strict_v3_008_...",
    "title": "金融机构客户受益所有人识别管理办法",
    "issuing_body": "中国人民银行",
    "doc_number": "中国人民银行令〔2025〕第12号",
    "effective_date": "2026-01-20",
    "articles": {
        "第1条": {"title": "立法目的", "content": "为了预防和遏制洗钱...", "modality": None},
        "第8条": {
            "title": "受益所有人识别标准",
            "content": "符合下列条件之一的自然人...",
            "modality": None,
            "thresholds": [
                {"condition": "股权/股份/合伙权益", "value": 0.25, "operator": ">="},
            ],
        },
        "第10条": {
            "title": "免于识别受益所有人的情形",
            "exemptions": ["机关法人", "事业单位", "基层群众性自治组织法人", ...],
        },
    },
}

# === 研究报告 ===
ResearchFacts = {
    "doc_id": "pack2_text01",
    "title": "XX行业研究报告",
    "author": "XX证券研究所",
    "date": "2025-XX-XX",
    "market_data": [
        {"indicator": "金融信创市场规模", "year": 2025, "value": 2500, "unit": "亿元", "type": "预测"},
        {"indicator": "银保渠道保费贡献率", "country": "韩国", "year": 2022, "value": 0.56, "type": "历史"},
    ],
    "company_data": [
        {"name": "宇信科技", "metric": "营收同比增速", "value": 0.0847, "year": 2025, "type": "预测"},
    ],
    "predictions": [...],
    "risk_factors": [...],
}
```

### 1.2 存储格式

- 每个文档 → 一个 `.facts.json` 文件（存储在 `data/facts/{domain}/{doc_id}.facts.json`）
- 总体积估算：100 文档 × 平均 3KB = 300KB（非常紧凑）
- 对比原始 PDF 总大小（可能数百 MB），压缩比 > 1000x
- 加载到内存：300KB → 毫秒级查询

## 二、工具层设计

### 2.1 工具注册表

```python
# fact_tools.py

class FactToolRegistry:
    """事实查询工具注册表，每个工具是一个纯函数"""

    tools = {
        # ---- 通用查询 ----
        "search_entity": {
            "description": "在文档事实库中搜索实体（公司名/产品名/法规名）",
            "params": {"domain": "str", "entity_name": "str", "fact_type": "str(optional)"},
            "returns": "匹配的实体事实 dict",
        },
        "get_financial_metric": {
            "description": "获取指定公司指定年度的财务指标值",
            "params": {"company": "str", "year": "int", "metric": "str"},
            "returns": "{value, unit, yoy_growth, source}",
        },
        "compare_financials": {
            "description": "比较两家公司的同一财务指标",
            "params": {"company_a": "str", "company_b": "str", "metric": "str", "year": "int"},
            "returns": "{company_a_value, company_b_value, comparison_result}",
        },

        # ---- 金融合同专属 ----
        "get_bond_terms": {
            "description": "获取债券发行条款",
            "params": {"doc_id": "str"},
            "returns": "发行规模/期限/利率/评级/担保方式等",
        },
        "get_intermediary": {
            "description": "获取债券中介机构信息（主承销商/受托管理人/律所/会所）",
            "params": {"doc_id": "str", "role": "str(optional)"},
            "returns": "中介机构名称列表",
        },

        # ---- 保险专属 ----
        "get_coverage": {
            "description": "获取保险产品的保障范围和赔付条件",
            "params": {"product_name_or_doc_id": "str", "scenario": "str(optional)"},
            "returns": "保障责任/免责条款/赔付比例/等待期",
        },
        "calculate_claim": {
            "description": "根据条款计算赔付金额",
            "params": {"product": "str", "calc_type": "str", "params": "dict"},
            "returns": "计算结果和计算过程",
        },

        # ---- 监管法规专属 ----
        "get_clause": {
            "description": "获取指定法规的指定条款全文",
            "params": {"regulation": "str", "article_num": "str"},
            "returns": "条款全文 + 效力等级标注",
        },
        "check_compliance": {
            "description": "检查选项中的行为是否符合法规要求",
            "params": {"regulation": "str", "action_desc": "str"},
            "returns": "合规/不合规 + 依据条款",
        },

        # ---- 研报专属 ----
        "get_market_data": {
            "description": "获取研报中的市场规模/增速数据",
            "params": {"indicator": "str", "year": "int(optional)"},
            "returns": "数据值 + 来源研报 + 历史/预测标记",
        },
    }
```

### 2.2 工具调用流程

```python
def query_facts_for_question(question_data, fact_store):
    """
    根据题目自动选择并调用工具，返回结构化事实。
    不消耗 API Token（纯本地计算）。
    """
    domain = question_data['domain']
    question = question_data['question']
    options = question_data['options']

    facts = {}

    # 1. 从题目中识别需要什么类型的工具
    tool_plan = plan_tools(domain, question, options)

    # 2. 依次调用本地工具
    for tool_name, tool_params in tool_plan:
        result = fact_store.call(tool_name, **tool_params)
        facts[tool_name] = result

    return facts
    # 返回的 facts 大小通常 < 500 字符，而原始 evidence 可能 5000 字符
```

## 三、Prompt 集成方式

### 3.1 当前 vs 改进后

**当前 Prompt (约 5000 字符的原始文本)**:
```
## 文档证据
【证据1 - 来源: text01】
广东省广晟控股集团有限公司
住所：广东省广州市天河区珠江新城路17号广晟国际大厦50-58楼
面向专业投资者公开发行2026年科技 innov...公司债券（第一期）募集说明书
本期债券发行金额：不超过10亿元（含10亿元）
发行人：广东省广晟控股集团有限公司
主体信用/债项评级：AAA/-
牵头主承销商/簿记管理人/债券受托管理人：中信证券股份有限公司
住所：广东省深圳市福田区中心三路8号卓越时代广场...
联席主承销商...
... [很多无关的地址/日期/声明文字]
...

## 问题
关于发行人的主体信用评级和发行规模，以下说法正确的是？
A. 主体信用评级为AA+，发行规模不超过50亿元
B. ...
```

**改进后 Prompt (约 800 字符的精准事实)**:
```
## 精准事实（由工具查询提取）

### text01 — 债券发行要素
| 项目 | 值 |
|------|-----|
| 发行人 | 广东省广晟控股集团有限公司 |
| 主体信用评级 | AAA |
| 发行规模 | ≤10亿元 |
| 债券期限 | 5年 |
| 主承销商 | 中信证券 |

### 评级说明
评级机构对发行人的主体评级为AAA，评级展望稳定。

## 问题
关于发行人的主体信用评级和发行规模，以下说法正确的是？
A. 主体信用评级为AA+，发行规模不超过50亿元  ← AAA vs AA+ 矛盾
B. 主体信用评级为AAA，发行规模不超过10亿元   ← 完全匹配
...
```

**信息密度提升**: 5000 字符 → 800 字符 (6.25x)
**关键信息占比**: ~20% → ~90%

## 四、实现阶段

### 阶段 1: 事实提取引擎 (2-3 小时)

新增文件 `fact_extractor.py`:
- `FactExtractor.extract_from_contract(text, doc_id)` → ContractFacts
- `FactExtractor.extract_from_report(text, doc_id)` → ReportFacts
- `FactExtractor.extract_from_insurance(text, doc_id)` → InsuranceFacts
- `FactExtractor.extract_from_regulation(text, doc_id)` → RegulationFacts
- `FactExtractor.extract_from_research(text, doc_id)` → ResearchFacts

每个 extractor 使用领域专用正则 + 关键词匹配从 PDF 文本中提取结构化事实。

### 阶段 2: 事实存储 + 索引 (1-2 小时)

新增文件 `fact_store.py`:
- `FactStore`: 内存字典 + JSON 文件持久化
- `FactStore.load_all()`: 启动时加载所有 `.facts.json` 到内存
- `FactStore.query(domain, filters)`: 类 SQL 的过滤查询
- `FactStore.compare(doc_a, doc_b, metric)`: 跨文档对比

### 阶段 3: 工具注册 + 查询路由 (1-2 小时)

新增文件 `fact_tools.py`:
- 实现上述所有工具的纯函数版本
- `plan_tools(domain, question, options)`: 从问题中自动推断需要调用的工具
- 基于关键词/正则识别：问题中有"信用评级"→ 调 get_bond_terms；有"现金价值"→ 调 calculate_claim

### 阶段 4: Prompt 模板适配 (1 小时)

修改 `domain_prompts.py`:
- 每个模板增加 `{structured_facts}` 占位符
- 事实以 Markdown 表格形式呈现
- 保留原始 `{context}` 作为兜底（当事实提取不完整时）

### 阶段 5: 集成到 answer_question 流程 (1 小时)

修改 `financial_qa_agent.py` `answer_question()`:
```python
# 新流程:
# 索引文档 → 提取结构化事实 → 工具查询 → 构建事实表 → Prompt
structured_facts = self.fact_store.query_for_question(question_data)
context = self._build_context(evidences)  # 保留原始证据作为补充
prompt = DomainPromptBuilder.build_prompt(
    domain, question, options, context, structured_facts  # 新增参数
)
```

## 五、预估收益

| 指标 | 当前 | 改进后 | 提升 |
|------|------|--------|------|
| 上下文平均大小 | ~4000 字符 | ~1200 字符 | 3.3x 压缩 |
| 关键信息密度 | ~25% | ~85% | 3.4x 提升 |
| 多选题准确率 | ~15% | ~35% | +20pp |
| 计算题准确率 | ~20% | ~50% | +30pp |
| Token 消耗 | 均值 4783/题 | 均值 ~2500/题 | 1.9x 节省 |

**预计综合提分: +8~12 分** (配合 CoT Prompt 改造可达 +14~20 分)

## 六、风险与缓解

| 风险 | 缓解措施 |
|------|----------|
| 事实提取不完整(漏提取) | 保留原始 evidence 作为兜底，双路并行 |
| 正则提取错误(单位/数值) | 数值交叉验证：表格值 vs 段落值 vs 上下文 |
| 新增文档类型未覆盖 | extractor 返回 unknown 标记 → 回退到原始检索 |
| 事实存储文件版本不一致 | 启动时自动检测 PDF 修改时间 → 增量重建 |
