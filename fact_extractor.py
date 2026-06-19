# fact_extractor.py
"""
结构化事实提取引擎 — 5领域全覆盖

从 PDF/TXT 文本中提取结构化事实（公司名、金额、评级、法条、指标等），
存储为紧凑的 dict 结构，供 FactStore 工具查询使用。

用法:
    extractor = FactExtractor()
    facts = extractor.extract(text, doc_id, domain)
    # facts 是 dict，可直接序列化为 .facts.json
"""
import re
from typing import Dict, Any, List, Optional, Tuple


class FactExtractor:
    """5领域结构化事实提取器"""

    # ================================================================
    # 领域路由
    # ================================================================
    _EXTRACTORS = {}  # 注册表，在类定义末尾填充

    @classmethod
    def extract(cls, text: str, doc_id: str, domain: str) -> Dict[str, Any]:
        """主入口：根据领域自动选择提取器"""
        extractor_fn = cls._EXTRACTORS.get(domain)
        if extractor_fn is None:
            # 未知领域 → 通用提取
            return cls._extract_generic(text, doc_id, domain)
        return extractor_fn(text, doc_id)

    # ================================================================
    # 1. 金融合同 — 债券募集说明书
    # ================================================================
    @classmethod
    def _extract_contract(cls, text: str, doc_id: str) -> Dict[str, Any]:
        """提取债券募集说明书的结构化事实"""
        facts = {"doc_id": doc_id, "domain": "financial_contracts", "type": "bond_prospectus"}

        # --- 发行人 ---
        issuer_match = re.search(r'发行人[：:\s]+([^\n]{4,60})', text)
        if issuer_match:
            facts["issuer_name"] = issuer_match.group(1).strip()

        # 住所
        addr_match = re.search(r'住\s*所[：:\s]+([^\n]{10,80})', text)
        if addr_match:
            facts["issuer_address"] = addr_match.group(1).strip()

        # --- 发行规模 ---
        size_match = re.search(
            r'(?:发行(?:规模|金额)|本期债券发行(?:规模|金额))\s*[：:为]?\s*'
            r'(?:不\s*超\s*过\s*)?(?:人民币\s*)?'
            r'(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            text
        )
        if size_match:
            num = float(size_match.group(1))
            unit_mult = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(size_match.group(2), 1)
            facts["issue_size"] = size_match.group().strip()
            facts["issue_size_value"] = num * unit_mult

        # --- 信用评级 ---
        rating_match = re.search(
            r'(?:主体信用|主体评级|信用评级|债项评级)[^：:\n]*[：:]\s*([A-Za-z+\-]{1,8}(?:/[A-Za-z+\-]{0,8})?)',
            text
        )
        if rating_match:
            facts["credit_rating"] = rating_match.group(1).strip()
        else:
            # 宽松匹配
            rating2 = re.search(r'(AAA|AA\+|AA|AA-|A\+|A)(?:/|-)?([A-Za-z+\-]{0,6})?', text[:2000])
            if rating2:
                facts["credit_rating"] = rating2.group()

        # --- 债券期限 ---
        term_match = re.search(r'(?:债券\s*)?期\s*限[：:\s]+([^\n]{2,30})', text)
        if term_match:
            facts["bond_term"] = term_match.group(1).strip()

        # --- 主承销商（在"中介机构"相关章节效果最好，封面页容易混入地址） ---
        uw_matches = re.findall(
            r'(?:牵头\s*)?主承销商[：:\s]+([一-龥]{2,20}(?:证券|银行|信托|基金|金融|资本)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
            text
        )
        if not uw_matches:
            # 宽松匹配: 在"承销"附近找公司实体
            uw_section = text[text.find('主承销'):text.find('主承销')+300] if '主承销' in text else ''
            uw_matches = re.findall(
                r'([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
                uw_section
            )
        if uw_matches:
            facts["lead_underwriter"] = list(dict.fromkeys(u.strip() for u in uw_matches))  # 去重保序
        else:
            # 从全文实体中找金融机构名
            all_finance = re.findall(
                r'([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
                text[:5000]
            )
            if all_finance:
                facts["lead_underwriter"] = list(dict.fromkeys(f.strip() for f in all_finance[:5]))

        # --- 受托管理人 ---
        trustee_match = re.search(
            r'(?:债券\s*)?受托管理人[：:\s]+([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
            text
        )
        if trustee_match:
            facts["bond_trustee"] = trustee_match.group(1).strip()

        # --- 担保方式 ---
        guarantee_match = re.search(
            r'担保\s*(?:方式|类型|安排)[：:\s]*([^\n]{4,60})', text
        )
        if guarantee_match:
            facts["guarantee_type"] = guarantee_match.group(1).strip()
        elif '连带责任保证' in text[:5000]:
            facts["guarantee_type"] = '连带责任保证'
        elif '抵押' in text[:5000]:
            facts["guarantee_type"] = '抵押担保'
        elif '无担保' in text[:5000] or '不设担保' in text[:5000]:
            facts["guarantee_type"] = '无担保'

        # --- 票面利率 ---
        rate_match = re.search(
            r'(?:票面\s*)?利率[：:\s]+([^\n]{2,30})', text
        )
        if rate_match:
            facts["coupon_rate"] = rate_match.group(1).strip()

        # --- 关键金额汇总 ---
        facts["key_amounts"] = cls._extract_all_amounts(text)

        # --- 特殊条款 ---
        special = []
        for clause in ['回售', '赎回', '调整票面利率', '交叉违约', '加速清偿']:
            if clause in text[:10000]:
                special.append(clause)
        if special:
            facts["special_clauses"] = special

        # --- 章节结构 ---
        facts["sections"] = cls._extract_sections(text, r'第[一二三四五六七八九十\d]+[章节条]')

        return facts

    # ================================================================
    # 2. 财务报告 — 年报/审计报告
    # ================================================================
    @classmethod
    def _extract_report(cls, text: str, doc_id: str) -> Dict[str, Any]:
        """提取财务年报的结构化事实"""
        facts = {"doc_id": doc_id, "domain": "financial_reports", "type": "annual_report"}

        # --- 公司名 ---
        company_match = re.search(
            r'([一-龥]{2,12}(?:集团|股份|有限|公司|科技|汽车|能源|银行))'
            r'(?:股份有限公司|有限责任公司|有限公司)?\s*(?:年度报告|年报|20\d{2})',
            text[:3000]
        )
        if company_match:
            facts["company"] = company_match.group(1).strip()

        # --- 财年 ---
        year_match = re.search(r'(20\d{2})\s*年(?:度|报)', text[:3000])
        if year_match:
            facts["fiscal_year"] = int(year_match.group(1))

        # --- 财务指标提取 ---
        metrics = {}

        # 定义指标模式: (指标名, 正则)
        metric_patterns = [
            ('营业收入', r'营[业]?[收]?\s*[总收]?入[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('营业成本', r'营[业]?成?本[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('净利润', r'净\s*利\s*润[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('归属于母公司净利润', r'归属于?母[公司]{0,2}的?\s*净利润[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('总资产', r'总\s*资\s*产[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('净资产', r'(?:净\s*资\s*产|归属于.*所有者权益)[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('研发投入', r'研[发發]投[入资][：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('经营活动现金流', r'经营活动[产生]*现金流量?净额[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
        ]

        for metric_name, pattern in metric_patterns:
            m = re.search(pattern, text)
            if m:
                value = float(m.group(1).replace(',', ''))
                unit = m.group(2) if m.lastindex >= 2 else ''
                multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
                metrics[metric_name] = {
                    "value": value * multiplier,
                    "unit": "元",
                    "display": f"{value}{unit}元" if unit else f"{value}元",
                }

        # 同比变化
        yoy_patterns = [
            (r'营[业]?[收]?\s*入?\s*(?:同比\s*)?(?:增[长長]|减[少小])\s*([\d.]+)\s*%', '营业收入同比'),
            (r'净\s*利\s*润\s*(?:同比\s*)?(?:增[长長]|减[少小])\s*([\d.]+)\s*%', '净利润同比'),
        ]
        for pattern, label in yoy_patterns:
            m = re.search(pattern, text)
            if m:
                if '同比' not in facts:
                    facts['yoy_changes'] = {}
                facts['yoy_changes'][label] = float(m.group(1))

        if metrics:
            facts["metrics"] = metrics

        # --- 资产负债率 ---
        alr_match = re.search(
            r'资产负债率[：:\s]*[约为]?\s*([\d.]+)\s*%', text
        )
        if alr_match:
            facts["asset_liability_ratio"] = float(alr_match.group(1))

        # --- 审计意见 ---
        if '标准无保留意见' in text:
            facts["audit_opinion"] = '标准无保留意见'
        elif '保留意见' in text:
            facts["audit_opinion"] = '保留意见'
        elif '无法表示意见' in text:
            facts["audit_opinion"] = '无法表示意见'

        # --- 关键金额 ---
        facts["key_amounts"] = cls._extract_all_amounts(text)

        return facts

    # ================================================================
    # 3. 保险条款
    # ================================================================
    @classmethod
    def _extract_insurance(cls, text: str, doc_id: str) -> Dict[str, Any]:
        """提取保险条款的结构化事实"""
        facts = {"doc_id": doc_id, "domain": "insurance", "type": "insurance_clause"}

        # --- 产品名 + 保险公司 ---
        product_match = re.search(
            r'([一-龥]{2,16}(?:财产|人寿|平安|太保|众安|国寿|泰康|新华|人保)[一-龥]{0,16})'
            r'(?:保险|股份有限公司|分公司)',
            text[:2000]
        )
        if product_match:
            facts["company"] = product_match.group(1).strip()

        # 产品全名
        full_name_match = re.search(
            r'《([^》]{8,80})》', text[:2000]
        )
        if full_name_match:
            facts["product_name"] = full_name_match.group(1).strip()

        # --- 保险责任 ---
        coverage_section = cls._extract_section_by_heading(text, r'保险责任|保障范围', 1500)
        if coverage_section:
            facts["coverage_summary"] = coverage_section[:800]

        # --- 责任免除 ---
        exclusion_section = cls._extract_section_by_heading(text, r'责任免除|免责条款', 1000)
        if exclusion_section:
            # 提取免除条款列表
            exclusions = re.findall(r'[（(]\s*([一二三四五六七八九十\d]+)\s*[）)]\s*([^；;。\n]{10,100})', exclusion_section)
            if exclusions:
                facts["exclusions"] = [f"({num}) {content.strip()}" for num, content in exclusions]
            else:
                facts["exclusions_raw"] = exclusion_section[:500]

        # --- 等待期 ---
        wait_match = re.search(
            r'等待期[：:\s]*([^\n。；;]{4,40})', text
        )
        if wait_match:
            facts["waiting_period"] = wait_match.group(1).strip()

        # --- 保险金额 ---
        amount_section = cls._extract_section_by_heading(text, r'保险金额|基本保额|保险金', 800)
        if amount_section:
            facts["insured_amount_info"] = amount_section[:400]

        # --- 现金价值 ---
        cv_match = re.search(
            r'现金价值[：:\s]*([^\n]{4,100})', text
        )
        if cv_match:
            facts["cash_value_rule"] = cv_match.group(1).strip()

        # --- 赔付比例 ---
        ratio_matches = re.findall(
            r'(?:给付|赔付|支付)\s*(?:比例|金额)[^。\n]*?(\d+(?:\.\d+)?)\s*%', text
        )
        if ratio_matches:
            facts["payout_ratios"] = [float(r) for r in ratio_matches]

        # --- 关键金额 ---
        facts["key_amounts"] = cls._extract_all_amounts(text)

        return facts

    # ================================================================
    # 4. 监管法规
    # ================================================================
    @classmethod
    def _extract_regulation(cls, text: str, doc_id: str) -> Dict[str, Any]:
        """提取监管法规的结构化事实"""
        facts = {"doc_id": doc_id, "domain": "regulatory", "type": "regulation"}

        # --- 法规标题 ---
        title_match = re.search(
            r'《([^》]{8,80})》', text[:500]
        )
        if title_match:
            facts["title"] = title_match.group(1).strip()
        else:
            # 正文首行
            first_line = text.strip().split('\n')[0]
            if len(first_line) > 10:
                facts["title"] = first_line[:100]

        # --- 发布机构 ---
        bodies = []
        for body in ['中国人民银行', '国家金融监督管理总局', '中国证券监督管理委员会',
                      '银保监会', '证监会', '国务院', '全国人民代表大会']:
            if body in text[:1000]:
                bodies.append(body)
        if bodies:
            facts["issuing_bodies"] = bodies

        # --- 令号/文号 ---
        order_match = re.search(
            r'([一-龥]{2,20}(?:令|公告|通知))\s*[〔\[]?\s*(\d{4})\s*[〕\]]?\s*第?\s*(\d+)\s*号',
            text[:500]
        )
        if order_match:
            facts["document_number"] = order_match.group().strip()

        # --- 施行日期 ---
        date_match = re.search(
            r'(?:自|于)\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:起\s*)?施行',
            text[:1000]
        )
        if date_match:
            facts["effective_date"] = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"

        # --- 条款提取 (按"第X条"分割) ---
        articles = {}
        # 找所有条款
        article_pattern = re.compile(
            r'第\s*([一二三四五六七八九十百千\d]+)\s*条\s*(.*?)(?=第[一二三四五六七八九十百千\d]+条|$)',
            re.DOTALL
        )
        for m in re.finditer(
            r'第\s*([一二三四五六七八九十百千\d]+)\s*条\s*((?:(?!第[一二三四五六七八九十百千\d]+条).)*)',
            text, re.DOTALL
        ):
            num = m.group(1).strip()
            content = m.group(2).strip()[:600]  # 最多600字符
            # 检测效力等级
            modality = None
            if '应当' in content or '必须' in content:
                modality = 'mandatory'
            elif '可以' in content and '应当' not in content:
                modality = 'permissive'
            if '不得' in content or '禁止' in content:
                modality = 'prohibitive'

            articles[f"第{num}条"] = {
                "content": content,
                "modality": modality,
            }

        if articles:
            facts["articles"] = articles
            facts["article_count"] = len(articles)

        # --- 章节 ---
        chapters = re.findall(r'第[一二三四五六七八九十\d]+章\s*[^\n]{2,40}', text[:2000])
        if chapters:
            facts["chapters"] = chapters

        return facts

    # ================================================================
    # 5. 研究报告
    # ================================================================
    @classmethod
    def _extract_research(cls, text: str, doc_id: str) -> Dict[str, Any]:
        """提取研究报告的结构化事实"""
        facts = {"doc_id": doc_id, "domain": "research", "type": "research_report"}

        # --- 标题 ---
        title_match = re.search(r'([^\n]{10,80}(?:报告|研究|分析|展望|预测|策略))', text[:500])
        if title_match:
            facts["title"] = title_match.group(1).strip()

        # --- 作者/机构 ---
        org_match = re.search(
            r'([一-龥]{2,12}(?:证券|基金|银行|研究|资本|投行))', text[:1000]
        )
        if org_match:
            facts["institution"] = org_match.group(1).strip()

        # --- 市场数据 ---
        market_data = []
        # 模式: "XX市场规模/预计/达到 XXXX 亿元"
        for m in re.finditer(
            r'([^\n，。]{2,30}(?:市场|行业)[^\n，。]{0,20})'
            r'(?:规模|预计|达到|约为|约|近|超过)\s*'
            r'(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*(?:元|美元|人民币)?'
            r'[^\n。]{0,30}(20\d{2})',
            text
        ):
            value = float(m.group(2))
            unit = m.group(3) or ''
            year_str = m.group(4)
            entity = m.group(1).strip()
            market_data.append({
                "entity": entity,
                "year": int(year_str) if year_str.isdigit() else year_str,
                "value_display": f"{m.group(2)}{unit}",
                "type": '预测' if any(w in m.group() for w in ['预计', '预测', '有望', '目标']) else '历史',
            })

        if market_data:
            facts["market_data"] = market_data[:20]

        # --- 公司数据 ---
        company_data = []
        for m in re.finditer(
            r'([一-龥]{2,12}(?:集团|股份|科技|公司|银行|汽车|能源))'
            r'[^\n。]{0,20}(20\d{2})\s*年?[^\n。]{0,10}'
            r'(?:营收|收入|净利润|增速|增长)'
            r'[^\n。]{0,10}'
            r'([\d.]+)\s*([%亿万千百]?)',
            text
        ):
            company_data.append({
                "company": m.group(1).strip(),
                "year": int(m.group(2)) if m.group(2).isdigit() else m.group(2),
                "metric_value": f"{m.group(3)}{m.group(4)}",
            })

        if company_data:
            facts["company_data"] = company_data[:20]

        # --- 关键金额 ---
        facts["key_amounts"] = cls._extract_all_amounts(text)

        return facts

    # ================================================================
    # 通用提取
    # ================================================================
    @classmethod
    def _extract_generic(cls, text: str, doc_id: str, domain: str = 'unknown') -> Dict[str, Any]:
        """通用事实提取（兜底）"""
        facts = {
            "doc_id": doc_id,
            "domain": domain,
            "type": "generic",
        }

        # 提取标题
        first_lines = [l.strip() for l in text.split('\n')[:5] if len(l.strip()) > 5]
        if first_lines:
            facts["title_candidates"] = first_lines[:3]

        # 提取所有实体名
        entities = []
        for m in re.finditer(r'([一-龥]{4,20}(?:公司|集团|银行|证券|保险|基金|有限|股份))', text[:3000]):
            e = m.group(1).strip()
            if e not in entities:
                entities.append(e)
        if entities:
            facts["entities"] = entities[:15]

        facts["key_amounts"] = cls._extract_all_amounts(text)

        return facts

    # ================================================================
    # 辅助工具
    # ================================================================
    @staticmethod
    def _extract_all_amounts(text: str) -> List[Dict[str, Any]]:
        """提取文本中所有金额表达"""
        amounts = []
        seen = set()
        for m in re.finditer(
            r'(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?\s*'
            r'(?:[^\n]{0,30}(?:人民币|美元|港元))?',
            text
        ):
            raw = m.group().strip()
            if raw in seen or len(raw) < 2:
                continue
            seen.add(raw)
            # 找上下文标签
            ctx_start = max(0, m.start() - 30)
            ctx_end = min(len(text), m.end() + 10)
            context = text[ctx_start:ctx_end].replace('\n', ' ')
            # 尝试提取标签
            label_match = re.search(r'([^\d\s]{2,20})(?:[：:是为]|$)', context)
            label = label_match.group(1).strip() if label_match else ''

            unit = m.group(2) or ''
            multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
            value = float(m.group(1)) * multiplier

            amounts.append({
                "label": label[:30],
                "display": raw,
                "value": value,
            })

        return amounts[:30]

    @staticmethod
    def _extract_sections(text: str, pattern: str) -> List[str]:
        """按正则模式提取章节标题"""
        return [m.group().strip() for m in re.finditer(pattern, text)]

    @staticmethod
    def _extract_section_by_heading(text: str, heading_pattern: str, max_chars: int = 1500) -> str:
        """提取某个标题下的内容块"""
        m = re.search(f'({heading_pattern})', text)
        if not m:
            return ''
        start = m.start()
        # 找到下一个同级标题
        next_heading = re.search(r'\n\s*(?:第[一二三四五六七八九十\d]+[章节条]|\d+[\.、])', text[start+10:])
        end = start + 10 + next_heading.start() if next_heading else min(len(text), start + max_chars)
        return text[start:end]


# ================================================================
# 注册提取器
# ================================================================
FactExtractor._EXTRACTORS = {
    'financial_contracts': FactExtractor._extract_contract,
    'financial_reports': FactExtractor._extract_report,
    'insurance': FactExtractor._extract_insurance,
    'regulatory': FactExtractor._extract_regulation,
    'research': FactExtractor._extract_research,
}


# ================================================================
# 测试
# ================================================================
if __name__ == '__main__':
    import json, os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import config

    extractor = FactExtractor()

    # 测试1: 金融合同
    print("=" * 60)
    print("1. 金融合同 — text01")
    print("=" * 60)
    path = os.path.join(config.get_raw_path('financial_contracts'), 'text01.pdf')
    if os.path.exists(path):
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            text = ''.join((p.extract_text() or '') + '\n' for p in pdf.pages[:3])
        facts = extractor.extract(text, 'text01', 'financial_contracts')
        for k, v in facts.items():
            if k not in ('key_amounts', 'sections', 'articles'):
                print(f"  {k}: {str(v)[:120]}")

    # 测试2: 监管法规
    print("\n" + "=" * 60)
    print("2. 监管法规 — strict_v3_008")
    print("=" * 60)
    reg_dir = os.path.join(config.get_raw_path('regulatory'), 'txt')
    reg_files = [f for f in os.listdir(reg_dir) if f.endswith('.txt')] if os.path.exists(reg_dir) else []
    if reg_files:
        with open(os.path.join(reg_dir, reg_files[0]), 'r', encoding='utf-8') as f:
            text = f.read()
        facts = extractor.extract(text, reg_files[0].replace('.txt', ''), 'regulatory')
        print(f"  title: {facts.get('title', 'N/A')[:100]}")
        print(f"  issuing_bodies: {facts.get('issuing_bodies')}")
        print(f"  effective_date: {facts.get('effective_date')}")
        print(f"  article_count: {facts.get('article_count')}")
        if 'articles' in facts:
            first_art = list(facts['articles'].keys())[0]
            print(f"  {first_art}: {facts['articles'][first_art]['content'][:100]}...")

    print("\n✅ fact_extractor.py — 5领域提取器就绪")
