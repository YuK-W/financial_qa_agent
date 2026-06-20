# claim_parser.py
"""
题目拆解与断言提取 — 阶段1 的核心模块

从题目+选项中拆解出结构化断言列表，驱动后续的定向字段提取和裁决。

用法:
    parser = ClaimParser()
    demand = parser.parse(question_data)
    # demand.field_list:  需要从文档提取的字段集合
    # demand.claims:      [{opt, field, operator, expect_value}, ...]
"""
import re
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field


# ================================================================
# 数据结构
# ================================================================
@dataclass
class Claim:
    """单个断言：描述某个选项对某个字段的期望值"""
    opt: str                        # 选项字母 A/B/C/D
    field: str                      # 字段名（如 credit_rating）
    field_label: str                # 字段中文名（如 "主体信用评级"）
    operator: str                   # eq / ne / lte / gte / contains / not_contains
    expect_raw: str                 # 期望值的原始文本
    expect_value: Any = None        # 数值化后的期望值（None=纯文本比较用）
    claim_text: str = ''            # 对应选项中的原文片段


@dataclass
class StructuredDemand:
    """阶段1 产出：结构化需求对象"""
    qid: str
    domain: str
    answer_format: str              # mcq / tf / multi
    question: str
    options: Dict[str, str]
    doc_ids: List[str]
    field_list: List[str] = field(default_factory=list)  # 需要提取的字段
    claims: List[Claim] = field(default_factory=list)    # 所有断言


# ================================================================
# 5 领域字段定义
# ================================================================
DOMAIN_FIELDS = {
    'financial_contracts': {
        # field_key → (中文标签, 从选项中提取的正则, 数值解析器 or None)
        'issuer_name':        ('发行人/发行主体', None, None),
        'credit_rating':      ('主体信用评级/债项评级', None, None),
        'issue_size':         ('发行规模/发行金额', None, 'amount'),
        'bond_term':          ('债券期限/发行期限', None, None),
        'coupon_rate':        ('票面利率/发行利率', None, None),
        'lead_underwriter':   ('主承销商/牵头主承销商', None, None),
        'bond_trustee':       ('受托管理人/债券受托管理人', None, None),
        'guarantee_type':     ('担保方式/担保类型', None, None),
    },
    'financial_reports': {
        'company':            ('公司/报告主体', None, None),
        'fiscal_year':        ('财年/年度', None, 'year'),
        'revenue':            ('营业收入', None, 'amount'),
        'net_profit':         ('净利润', None, 'amount'),
        'total_assets':       ('总资产', None, 'amount'),
        'total_liabilities':  ('总负债', None, 'amount'),
        'net_assets':         ('净资产', None, 'amount'),
        'asset_liability_ratio': ('资产负债率', None, 'percent'),
        'audit_opinion':      ('审计意见', None, None),
    },
    'insurance': {
        'product_name':       ('产品名称', None, None),
        'company':            ('保险公司', None, None),
        'waiting_period':     ('等待期', None, None),
        'coverage_summary':   ('保障范围', None, None),
        'payout_ratio':       ('赔付比例', None, 'percent'),
        'cash_value_rule':    ('现金价值规则', None, None),
        'exclusions':         ('免责条款', None, None),
        'death_benefit_rule': ('身故保险金规则', None, None),
        'account_value_rule': ('账户价值规则', None, None),
        'initial_fee_rate':   ('初始费用率', None, 'percent'),
    },
    'regulatory': {
        'regulation_title':   ('法规名称', None, None),
        'issuing_body':       ('发布机构', None, None),
        'article_num':        ('条款编号', None, None),
        'article_content':    ('条款内容', None, None),
        'modality':           ('效力等级(应当/可以/不得)', None, None),
        'effective_date':     ('施行日期', None, None),
    },
    'research': {
        'institution':        ('研究机构', None, None),
        'market_size':        ('市场规模', None, 'amount'),
        'growth_rate':        ('增速/增长率', None, 'percent'),
        'investment_rating':  ('投资评级', None, None),
        'target_price':       ('目标价', None, 'amount'),
        'forecast_revenue':   ('预测营收', None, 'amount'),
    },
}

# ================================================================
# ClaimParser
# ================================================================
class ClaimParser:
    """将题目+选项拆解为结构化断言列表"""

    def parse(self, question_data: Dict[str, Any]) -> StructuredDemand:
        """
        主入口：解析题目 → 产出具结构化的需求对象。

        Args:
            question_data: 题目 dict
                {qid, domain, question, options, answer_format, doc_ids?}

        Returns:
            StructuredDemand: {qid, domain, answer_format, question,
                               options, doc_ids, field_list, claims}
        """
        qid = question_data.get('qid', '')
        domain = question_data.get('domain', 'financial_contracts')
        question = question_data.get('question', '')
        options = question_data.get('options', {})
        answer_format = question_data.get('answer_format', 'mcq')
        doc_ids = question_data.get('doc_ids', [])

        demand = StructuredDemand(
            qid=qid,
            domain=domain,
            answer_format=answer_format,
            question=question,
            options=options,
            doc_ids=doc_ids,
        )

        # 获取该领域的字段定义
        fields_def = DOMAIN_FIELDS.get(domain, DOMAIN_FIELDS['financial_contracts'])

        # 对每个选项提取断言
        all_field_keys = set()
        for opt_letter in ['A', 'B', 'C', 'D']:
            if opt_letter not in options:
                continue
            opt_text = options[opt_letter]
            claims = self._extract_claims_from_option(
                opt_letter, opt_text, domain, fields_def, question
            )
            demand.claims.extend(claims)
            for c in claims:
                all_field_keys.add(c.field)

        demand.field_list = list(all_field_keys)

        # 补充：从问题本身也提取需要查的字段
        q_fields = self._extract_fields_from_question(question, domain, fields_def)
        for f in q_fields:
            if f not in all_field_keys:
                all_field_keys.add(f)

        # 保险领域：始终包含核心字段（因为题目通常是计算题而非字段匹配题）
        if domain == 'insurance' and not all_field_keys:
            all_field_keys = {'product_name', 'company', 'death_benefit_rule',
                             'cash_value_rule', 'payout_ratio', 'account_value_rule'}

        demand.field_list = list(all_field_keys)

        return demand

    # ================================================================
    # 选项 → 断言拆解
    # ================================================================
    def _extract_claims_from_option(
        self, opt: str, opt_text: str, domain: str,
        fields_def: Dict, question: str
    ) -> List[Claim]:
        """
        从一个选项文本中拆解出所有断言。

        策略（按领域+字段）：
          1. 对每个字段定义，尝试用多种模式匹配选项中的期望值
          2. 数值类字段额外做数值解析
        """
        claims = []

        if domain == 'financial_contracts':
            claims.extend(self._parse_contract_option(opt, opt_text, question))
        elif domain == 'financial_reports':
            claims.extend(self._parse_report_option(opt, opt_text, question))
        elif domain == 'insurance':
            claims.extend(self._parse_insurance_option(opt, opt_text, question))
        elif domain == 'regulatory':
            claims.extend(self._parse_regulatory_option(opt, opt_text, question))
        elif domain == 'research':
            claims.extend(self._parse_research_option(opt, opt_text, question))

        return claims

    # ================================================================
    # 领域专用选项解析
    # ================================================================

    def _parse_contract_option(self, opt: str, opt_text: str, question: str) -> List[Claim]:
        """解析金融合同选项的断言"""
        claims = []

        # 发行人名称
        for m in re.finditer(
            r'(?:发行人|发行主体|公司)[是为：:]*\s*([一-龥]{2,20}(?:集团|股份|有限|公司|科技|控股)[一-龥]{0,20}(?:有限公司|股份有限公司|公司|集团)?)',
            opt_text
        ):
            claims.append(Claim(opt, 'issuer_name', '发行人',
                               'contains', m.group(1).strip()))

        # 信用评级
        for m in re.finditer(
            r'(?:信用评级|主体评级|债项评级)[是为：:]*\s*([A-Ca-c]{1,4}[+\-]?)',
            opt_text
        ):
            claims.append(Claim(opt, 'credit_rating', '信用评级',
                               'eq', m.group(1).strip().upper()))
        # 也匹配中文评级上下文: "评级为 AAA" / "AA+ 级"
        for m in re.finditer(r'(?<![A-Za-z])([A-Ca-c]{1,4}[+\-]?)(?:\s*级)?', opt_text):
            rating = m.group(1).strip().upper()
            if rating and len(rating) >= 1 and rating[0] in 'ABC':
                claims.append(Claim(opt, 'credit_rating', '信用评级',
                                   'eq', rating))

        # 发行规模
        for m in re.finditer(
            r'(?:发行规模|发行金额)\s*[：:为]?\s*'
            r'(?:不\s*超\s*过\s*)?\s*'
            r'(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            opt_text
        ):
            num = float(m.group(1))
            unit = m.group(2) or ''
            multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
            claims.append(Claim(opt, 'issue_size', '发行规模',
                               'eq', m.group().strip(), num * multiplier))

        # 债券期限
        for m in re.finditer(
            r'(?:期限|债券期限)[是为：:]*\s*(\d+)\s*年',
            opt_text
        ):
            claims.append(Claim(opt, 'bond_term', '债券期限',
                               'eq', m.group(1).strip(), int(m.group(1))))

        # 主承销商
        for m in re.finditer(
            r'(?:主承销商|牵头主承销商|承销商)[是为：:]*\s*'
            r'([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
            opt_text
        ):
            claims.append(Claim(opt, 'lead_underwriter', '主承销商',
                               'contains', m.group(1).strip()))

        # 受托管理人
        for m in re.finditer(
            r'(?:受托管理人|债券受托管理人)[是为：:]*\s*'
            r'([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
            opt_text
        ):
            claims.append(Claim(opt, 'bond_trustee', '受托管理人',
                               'contains', m.group(1).strip()))

        # 担保方式
        for m in re.finditer(
            r'(?:担保|保证)[^。;；\n]{0,30}(?:方式|类型)?[是为：:]*\s*([^\n，。;；]{2,40})',
            opt_text
        ):
            claims.append(Claim(opt, 'guarantee_type', '担保方式',
                               'contains', m.group(1).strip()))
        # 直接匹配担保类型关键词
        for kw in ['连带责任保证', '抵押担保', '质押担保', '无担保']:
            if kw in opt_text:
                claims.append(Claim(opt, 'guarantee_type', '担保方式',
                                   'contains', kw))

        # 票面利率
        for m in re.finditer(
            r'(?:票面利率|发行利率)[是为：:]*\s*(\d+(?:\.\d+)?)\s*%',
            opt_text
        ):
            claims.append(Claim(opt, 'coupon_rate', '票面利率',
                               'eq', m.group().strip(), float(m.group(1))))

        return claims

    def _parse_report_option(self, opt: str, opt_text: str, question: str) -> List[Claim]:
        """解析财务报告选项的断言"""
        claims = []

        # 公司名
        for m in re.finditer(
            r'([一-龥]{2,12}(?:集团|股份|科技|公司|银行|汽车|能源)[一-龥]{0,20}(?:有限公司|股份有限公司|公司)?)',
            opt_text
        ):
            name = m.group(1).strip()
            if len(name) >= 4:
                claims.append(Claim(opt, 'company', '公司', 'contains', name))

        # 财年
        for m in re.finditer(r'(20\d{2})\s*年', opt_text):
            claims.append(Claim(opt, 'fiscal_year', '财年',
                               'eq', m.group(1), int(m.group(1))))

        # 财务指标（用 \S* 替代 [^。;；\n] 避免回溯吞数字）
        metric_patterns = [
            ('revenue', r'(?:营业收入|营收)\S{0,10}(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('net_profit', r'(?:净利润|净利)\S{0,10}(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('total_assets', r'(?:总资产)\S{0,10}(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('total_liabilities', r'(?:总负债)\S{0,10}(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
            ('net_assets', r'(?:净资产|所有者权益)\S{0,10}(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?'),
        ]
        for field_key, pattern in metric_patterns:
            for m in re.finditer(pattern, opt_text):
                num = float(m.group(1))
                unit = m.group(2) or ''
                multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
                claims.append(Claim(opt, field_key, field_key,
                                   'eq', m.group().strip(), num * multiplier))

        # 资产负债率
        for m in re.finditer(r'(?:资产负债率)[^。;；\n]{0,10}(\d+(?:\.\d+)?)\s*%', opt_text):
            claims.append(Claim(opt, 'asset_liability_ratio', '资产负债率',
                               'eq', m.group().strip(), float(m.group(1))))

        # 审计意见
        for kw in ['标准无保留意见', '保留意见', '无法表示意见', '否定意见']:
            if kw in opt_text:
                claims.append(Claim(opt, 'audit_opinion', '审计意见',
                                   'eq', kw))

        return claims

    def _parse_insurance_option(self, opt: str, opt_text: str, question: str) -> List[Claim]:
        """解析保险选项的断言——产品名、数值比较"""
        claims = []

        # 产品名（保险产品通常有特定命名模式）
        for m in re.finditer(
            r'([一-龥A-Za-z]{3,20}(?:保险|寿险|年金|万能|分红|投连|健康|医疗|意外)'
            r'(?:[（(][^)）]{0,20}[)）])?)',
            opt_text
        ):
            name = m.group(1).strip()
            if len(name) >= 4 and name not in ['保险金额', '保险费', '保险责任']:
                claims.append(Claim(opt, 'product_name', '产品名称',
                                   'contains', name))

        # 数值比较（括号中的金额: "平安智盈人生(90万)"）
        for m in re.finditer(
            r'[（(]\s*(\d+(?:\.\d+)?)\s*([万亿千百]?)\s*(?:元|万)?\s*[)）]',
            opt_text
        ):
            num = float(m.group(1))
            unit = m.group(2) or ''
            multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
            value = num * multiplier
            # 找前文的产品名
            prefix = opt_text[:m.start()].strip()[-30:]
            prod_m = re.search(r'([一-龥A-Za-z]{3,20}(?:保险|寿险|年金|万能))', prefix)
            prod_name = prod_m.group(1) if prod_m else ''
            claims.append(Claim(opt, 'death_benefit_rule', '身故保险金/现金价值',
                               'eq', f'{prod_name}={m.group().strip()}', value))

        # 等待期
        for m in re.finditer(r'(?:等待期|观察期)[是为：:]*\s*(\d+)\s*(?:天|日|个月|年)', opt_text):
            claims.append(Claim(opt, 'waiting_period', '等待期',
                               'eq', m.group().strip(), int(m.group(1))))

        # 赔付比例
        for m in re.finditer(r'(?:赔付|给付|支付)\s*(?:比例)?[^。;；\n]{0,10}(\d+(?:\.\d+)?)\s*%', opt_text):
            claims.append(Claim(opt, 'payout_ratio', '赔付比例',
                               'eq', m.group().strip(), float(m.group(1))))

        # 免责条款关键词
        for kw in ['故意行为', '战争', '核辐射', '核污染', '军事冲突', '自杀',
                   '违法犯罪', '酒后驾驶', '无证驾驶']:
            if kw in opt_text:
                claims.append(Claim(opt, 'exclusions', '免责条款',
                                   'contains', kw))

        # 现金价值 / 账户价值
        for m in re.finditer(
            r'(?:现金价值|账户价值|万能账户)[是为：:]*\s*(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            opt_text
        ):
            num = float(m.group(1))
            unit = m.group(2) or ''
            multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
            claims.append(Claim(opt, 'cash_value_rule', '现金价值',
                               'eq', m.group().strip(), num * multiplier))

        return claims

    def _parse_regulatory_option(self, opt: str, opt_text: str, question: str) -> List[Claim]:
        """解析监管法规选项的断言"""
        claims = []

        # 法规名
        for m in re.finditer(r'《([^》]{4,60})》', opt_text):
            claims.append(Claim(opt, 'regulation_title', '法规名称',
                               'contains', m.group(1).strip()))

        # 条款编号
        for m in re.finditer(r'第\s*([一二三四五六七八九十百千\d]+)\s*条', opt_text):
            claims.append(Claim(opt, 'article_num', '条款编号',
                               'eq', '第' + m.group(1) + '条'))

        # 效力等级
        for kw, mod in [('应当', 'mandatory'), ('必须', 'mandatory'),
                        ('可以', 'permissive'), ('不得', 'prohibitive'),
                        ('禁止', 'prohibitive')]:
            if kw in opt_text:
                claims.append(Claim(opt, 'modality', '效力等级', 'contains', kw))

        return claims

    def _parse_research_option(self, opt: str, opt_text: str, question: str) -> List[Claim]:
        """解析研究报告选项的断言"""
        claims = []

        # 机构名
        for m in re.finditer(
            r'([一-龥]{2,12}(?:证券|基金|银行|研究|资本|投行))',
            opt_text
        ):
            claims.append(Claim(opt, 'institution', '研究机构',
                               'contains', m.group(1).strip()))

        # 市场规模
        for m in re.finditer(
            r'(?:规模|市场)\S{0,10}(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            opt_text
        ):
            num = float(m.group(1))
            unit = m.group(2) or ''
            multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
            claims.append(Claim(opt, 'market_size', '市场规模',
                               'eq', m.group().strip(), num * multiplier))

        # 增长率
        for m in re.finditer(r'(?:增速|增长率|增长)[^。;；\n]{0,10}(\d+(?:\.\d+)?)\s*%', opt_text):
            claims.append(Claim(opt, 'growth_rate', '增长率',
                               'eq', m.group().strip(), float(m.group(1))))

        # 投资评级
        for kw in ['买入', '增持', '中性', '减持', '卖出']:
            if kw in opt_text:
                claims.append(Claim(opt, 'investment_rating', '投资评级',
                                   'eq', kw))

        return claims

    # ================================================================
    # 从问题文本提取需要查询的字段
    # ================================================================
    def _extract_fields_from_question(
        self, question: str, domain: str, fields_def: Dict
    ) -> List[str]:
        """从问题文本中补充可能需要查询的字段"""
        fields = set()

        field_keywords = {
            'issuer_name': ['发行人', '发行主体', '公司名称'],
            'credit_rating': ['信用评级', '主体评级', '债项评级', '评级'],
            'issue_size': ['发行规模', '发行金额', '规模', '金额'],
            'bond_term': ['期限', '债券期限'],
            'coupon_rate': ['票面利率', '利率'],
            'lead_underwriter': ['主承销商', '承销商', '牵头'],
            'bond_trustee': ['受托管理人', '受托管理'],
            'guarantee_type': ['担保', '保证'],
            'company': ['公司', '企业', '集团'],
            'revenue': ['营业收入', '营收'],
            'net_profit': ['净利润', '净利'],
            'total_assets': ['总资产'],
            'asset_liability_ratio': ['资产负债率'],
            'audit_opinion': ['审计意见', '审计'],
            'waiting_period': ['等待期', '犹豫期'],
            'payout_ratio': ['赔付', '给付比例', '给付', '报销'],
            'exclusions': ['免责', '免除', '不保'],
            'death_benefit_rule': ['身故保险金', '身故金', '身故', '死亡'],
            'account_value_rule': ['账户价值', '万能账户', '保单账户', '个人账户'],
            'initial_fee_rate': ['初始费用', '初始费'],
            'product_name': ['产品', '保险', '寿险', '年金', '万能', '养老'],
            'cash_value_rule': ['现金价值', '退保'],
            'regulation_title': ['法规', '办法', '规定'],
            'article_num': ['第.*条', '条款'],
            'effective_date': ['施行', '生效日期'],
            'modality': ['应当', '可以', '不得', '必须', '禁止'],
            'investment_rating': ['评级', '买入', '增持'],
            'growth_rate': ['增速', '增长'],
        }

        for field_key, keywords in field_keywords.items():
            if field_key not in fields_def:
                continue
            for kw in keywords:
                if kw in question:
                    fields.add(field_key)
                    break

        return list(fields)


# ================================================================
# 测试
# ================================================================
if __name__ == '__main__':
    parser = ClaimParser()

    # 测试1: 金融合同单选题
    test1 = {
        'qid': 'fc_001',
        'domain': 'financial_contracts',
        'question': '关于发行人主体信用评级和发行规模，以下说法正确的是？',
        'options': {
            'A': '发行人为广东省广晟控股集团有限公司，信用评级AAA，发行规模不超过10亿元',
            'B': '发行人为深圳租赁有限公司，信用评级AA+，发行规模不超过50亿元',
            'C': '发行人为广东省广晟控股集团有限公司，信用评级AA+，发行规模不超过50亿元',
            'D': '发行人为深圳租赁有限公司，信用评级AAA，发行规模不超过10亿元',
        },
        'answer_format': 'mcq',
        'doc_ids': ['text01', 'text02'],
    }
    demand = parser.parse(test1)
    print(f"题目: {demand.qid}")
    print(f"需要提取的字段: {demand.field_list}")
    print(f"断言数: {len(demand.claims)}")
    for c in demand.claims:
        print(f"  [{c.opt}] {c.field_label}: '{c.expect_raw}' "
              f"(op={c.operator}, val={c.expect_value})")

    # 测试2: 监管法规
    test2 = {
        'qid': 'reg_001',
        'domain': 'regulatory',
        'question': '根据《金融机构客户受益所有人识别管理办法》，关于受益所有人识别标准，以下说法正确的是？',
        'options': {
            'A': '持股25%以上应当识别为受益所有人',
            'B': '持股50%以上应当识别为受益所有人',
        },
        'answer_format': 'mcq',
        'doc_ids': ['strict_v3_008'],
    }
    demand2 = parser.parse(test2)
    print(f"\n题目: {demand2.qid}")
    print(f"需要提取的字段: {demand2.field_list}")
    print(f"断言数: {len(demand2.claims)}")
    for c in demand2.claims:
        print(f"  [{c.opt}] {c.field_label}: '{c.expect_raw}' "
              f"(op={c.operator}, val={c.expect_value})")
