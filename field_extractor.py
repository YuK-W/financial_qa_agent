# field_extractor.py
"""
按需字段定向提取 — 阶段2 的核心模块

从文档全文中，按 field_list 精准提取指定字段的值。
复用 FactExtractor 的正则模式，但不限页数、不预提取全部字段。

用法:
    extractor = FieldExtractor()
    values = extractor.extract_fields(full_text, domain, ['issuer_name', 'credit_rating'])
    # → {issuer_name: "广东省广晟控股集团有限公司", credit_rating: "AAA"}
"""
import re
from typing import Dict, Any, List, Optional, Tuple


class FieldExtractor:
    """按需字段提取器：给定字段名列表 → 返回字段值字典"""

    # ================================================================
    # 5 领域 × 字段 → 提取正则表（从 FactExtractor 精简迁移）
    # 每个字段可有多条正则（按优先级排列，第一条匹配即返回）
    # ================================================================
    _PATTERNS: Dict[str, Dict[str, List[str]]] = {
        # ============================================================
        # 金融合同
        # ============================================================
        'financial_contracts': {
            'issuer_name': [
                r'发行人[：:\s]+([^\n]{4,60})',
                r'发行主体[：:\s]+([^\n]{4,60})',
                r'([一-龥]{4,20}(?:集团|控股)[一-龥]{0,20}(?:有限公司|股份有限公司|公司|集团))\s*(?:募集|发行)',
            ],
            'credit_rating': [
                r'(?:主体信用|主体评级|信用评级|债项评级)[^：:\n]*[：:]\s*([A-Za-z+\-]{1,8}(?:/[A-Za-z+\-]{0,8})?)',
                r'(A{1,3}[+\-]?|B{1,3}[+\-]?|C{1,3}[+\-]?)(?:/|-)?([A-Za-z+\-]{0,6})?',
            ],
            'issue_size': [
                r'(?:发行(?:规模|金额)|本期债券发行(?:规模|金额))\s*[：:为]?\s*(?:不\s*超\s*过\s*)?(?:人民币\s*)?(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
                r'(?:发行(?:规模|金额))\s*[：:为]?\s*([^\n]{2,40})',
            ],
            'bond_term': [
                r'(?:债券\s*)?期\s*限[：:\s]+([^\n]{2,30})',
                r'(\d+)\s*年\s*(?:期|债券)',
            ],
            'coupon_rate': [
                r'(?:票面\s*)?利率[：:\s]+([^\n]{2,30})',
                r'(\d+(?:\.\d+)?)\s*%\s*(?:利率|票面)',
            ],
            'lead_underwriter': [
                r'(?:牵头\s*)?主承销商[：:\s]+([一-龥]{2,20}(?:证券|银行|信托|基金|金融|资本)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
                r'主承销商[：:\s]+([^\n]{4,80})',
            ],
            'bond_trustee': [
                r'(?:债券\s*)?受托管理人[：:\s]+([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
                r'受托管理人[：:\s]+([^\n]{4,60})',
            ],
            'guarantee_type': [
                r'担保\s*(?:方式|类型|安排)[：:\s]*([^\n]{4,60})',
            ],
        },

        # ============================================================
        # 财务报告
        # ============================================================
        'financial_reports': {
            'company': [
                r'([一-龥]{2,12}(?:集团|股份|有限|公司|科技|汽车|能源|银行))'
                r'(?:股份有限公司|有限责任公司|有限公司)?\s*(?:年度报告|年报|20\d{2})',
                r'公司名称[：:\s]*([^\n]{4,60})',
            ],
            'fiscal_year': [
                r'(20\d{2})\s*年(?:度|报)',
            ],
            'revenue': [
                r'营[业]?[收]?\s*[总收]?入[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            ],
            'net_profit': [
                r'净\s*利\s*润[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            ],
            'total_assets': [
                r'总\s*资\s*产[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            ],
            'total_liabilities': [
                r'总\s*负\s*债[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            ],
            'net_assets': [
                r'(?:净\s*资\s*产|归属于.*所有者权益)[：:\s]*[约为]?\s*([\d,]+(?:\.\d+)?)\s*([亿万千百]?)\s*元?',
            ],
            'asset_liability_ratio': [
                r'资产负债率[：:\s]*[约为]?\s*([\d.]+)\s*%',
            ],
            'audit_opinion': [
                r'(标准无保留意见|保留意见|无法表示意见|否定意见)',
            ],
        },

        # ============================================================
        # 保险条款
        # ============================================================
        'insurance': {
            'product_name': [
                # 格式: "平安智盈金生专属商业养老保险" 或 "国寿增益宝终身寿险（万能型）"
                r'([一-龥A-Za-z]{4,30}(?:专属商业养老保险|终身寿险|年金保险|医疗保险|重大疾病保险|意外伤害保险|护理保险|定期寿险|两全保险)[（(][^)）]{0,30}[)）]?(?:（[^)）]+）)?)',
                # 险种简称
                r'险种简称[：:]\s*([^\n]{2,20})',
                # 条款标题行（在"XX条款"中提取产品名）
                r'([一-龥A-Za-z]{4,30}(?:保险|寿险|年金|万能|分红|投连|健康)[^条]{0,20})条款',
            ],
            'company': [
                # 通用: 中国XX保险股份有限公司/有限公司 (覆盖 中国人寿/平安人寿/太平洋 等)
                r'(中国[一-龥]{2,16}保险(?:股份有限公司|有限公司|分公司))',
                # 短格式 or 阅读指引
                r'(?:我们|本公司)[是指]+\s*([一-龥]{4,30}保险(?:股份有限公司|有限公司|分公司))',
                r'^(平安[一-龥]{2,10}|中国[一-龥]{2,10}(?:人寿|保险))',
            ],
            'waiting_period': [
                r'等待期[：:\s]*([^\n。；;]{4,40})',
                r'犹豫期[为是]?\s*(\d+)\s*[日天]',
            ],
            'coverage_summary': [
                r'保险责任\s*(.*?)(?=责任免除|第[一二三四五六七八九十\d]+条\s*责任免除|$)',
            ],
            'payout_ratio': [
                r'(?:给付|赔付|支付)\s*(?:比例|金额)?[^。\n]*?(\d+(?:\.\d+)?)\s*%',
                r'身故给付比例[为：:\s]*(\d+(?:\.\d+)?)\s*%',
            ],
            'cash_value_rule': [
                r'现金价值[：:\s\n]*(.{40,500})',
                r'(?:本合同|保单)\s*现金价值[^。\n]{0,50}([^。]{20,400})',
            ],
            'exclusions': [
                r'责任免除[：:\s]*(.*?)(?=保险金|[第第]\s*[一二三四五六七八九十\d]+\s*条\s*如何|$)',
            ],
            # 保险领域新增关键字段（贪婪捕获 + 质量过滤）
            'death_benefit_rule': [
                r'(?:身故保险金|身故保险金额)\s*\n?(.{100,600})',
                r'(?:被保险人身故|被保险人于).{0,80}(?:按|给付|本合同|下列).{20,500}',
            ],
            'account_value_rule': [
                r'(?:个人账户价值|保单账户价值|投资组合账户价值)[：:\s]*(.{30,500})',
            ],
            'initial_fee_rate': [
                r'初始费用[^。\n]{0,30}(\d+(?:\.\d+)?)\s*%',
            ],
        },

        # ============================================================
        # 监管法规
        # ============================================================
        'regulatory': {
            'regulation_title': [
                r'《([^》]{8,80})》',
            ],
            'issuing_body': [
                r'(中国人民银行|国家金融监督管理总局|中国证券监督管理委员会|银保监会|证监会|国务院|全国人民代表大会)',
            ],
            'article_content': [
                r'',  # 动态填充
            ],
            'effective_date': [
                r'(?:自|于)\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:起\s*)?施行',
            ],
        },

        # ============================================================
        # 研究报告
        # ============================================================
        'research': {
            'institution': [
                r'([一-龥]{2,12}(?:证券|基金|银行|研究|资本|投行))',
            ],
            'market_size': [
                r'([^\n，。]{2,30}(?:市场|行业)[^\n，。]{0,20})'
                r'(?:规模|预计|达到|约为|约|近|超过)\s*'
                r'(\d+(?:\.\d+)?)\s*([亿万千百]?)\s*(?:元|美元|人民币)?',
            ],
            'growth_rate': [
                r'(?:增速|增长率|增长)\s*(\d+(?:\.\d+)?)\s*%',
            ],
            'investment_rating': [
                r'(买入|增持|中性|减持|卖出)',
            ],
        },
    }

    # ================================================================
    # 主接口
    # ================================================================
    def extract_fields(self, full_text: str, domain: str,
                       field_list: List[str]) -> Dict[str, Any]:
        """
        按字段清单定向提取。

        Args:
            full_text: 文档全文
            domain: 领域名
            field_list: 需要提取的字段名列表

        Returns:
            {field_key: value, ...}
            value 格式:
              - 匹配成功: 字符串值
              - 数值字段: {'raw': str, 'value': float, 'unit': str}
              - 匹配失败: None
        """
        patterns = self._PATTERNS.get(domain, {})
        result = {}

        # 保险领域：跳过阅读指引，从正文开始搜索规则
        search_text = full_text
        if domain == 'insurance':
            body_start = self._find_insurance_body_start(full_text)
            if body_start > 0:
                search_text = full_text[body_start:]

        for field_key in field_list:
            if field_key not in patterns:
                result[field_key] = None
                continue

            # 先用全文（含阅读指引）提取产品名和公司名
            if field_key in ('product_name', 'company'):
                value = self._try_extract(full_text, field_key, patterns[field_key], domain)
            else:
                # 规则类字段：优先在正文搜索，正文无匹配再回退全文
                value = self._try_extract(search_text, field_key, patterns[field_key], domain)
                if value is None:
                    value = self._try_extract(full_text, field_key, patterns[field_key], domain)

            result[field_key] = value

        return result

    # ================================================================
    # 保险文档：定位正文起始（跳过阅读指引+条款目录）
    # ================================================================
    @staticmethod
    def _find_insurance_body_start(text: str) -> int:
        """
        找到保险文档正文的起始位置。
        保险文档结构: 文件头 → 阅读指引 → 条款目录 → 正文条款
        支持两种编号: 第X条（中国人寿） 和 X.X（平安）
        """
        # 策略1：找"条款目录"→ 目录结束 → 正文第一条
        toc_match = re.search(r'条款目录\s*\n', text)
        if toc_match:
            after_toc = text[toc_match.end():]
            # 搜索正文第一条（支持"第X条"和"X.X"两种编号）
            body_match = re.search(
                r'(?:第[一二三四五六七八九十\d]+条|第[一二三四五六七八九十\d]+章'
                r'|\d+\.\d+\s+(?:保险责任|保险期间|合同构成))',
                after_toc
            )
            if body_match:
                return toc_match.end() + body_match.start()

        # 策略2：找"XX条款"标题后面的正文
        clause_title = re.search(
            r'(?:条款|利益条款)\s*\n\s*(?:第[一二三四五六七八九十\d]+条|第一条|\d+\.\d+)',
            text
        )
        if clause_title:
            return clause_title.start()

        # 策略3：找"X.X 保险责任"等正文特征行（跳过阅读指引的"1.1 保险责任"目录行）
        body_section = re.search(
            r'\n(\d+\.\d+(?:\.\d+)?)\s+(保险责任|保险期间|保险合同构成|投保范围)\s*\n',
            text
        )
        if body_section:
            return body_section.start()

        # 策略4：找"公司全称\n产品名条款" 行 —— 正文最可靠的起始标记
        company_body = re.search(
            r'(?:保险股份有限公司|保险有限公司|保险公司)\s*\n\s*([一-龥A-Za-z]{4,30}(?:保险|寿险|年金|万能|健康)[^条]{0,30})条款',
            text
        )
        if company_body:
            return company_body.start()

        return 0  # 找不到 → 返回全文

    def _try_extract(self, text: str, field_key: str,
                     pattern_list: List[str], domain: str) -> Any:
        """按优先级尝试多条正则，返回第一条匹配结果"""
        # 规则类字段：需要质量过滤
        rule_fields = {'death_benefit_rule', 'cash_value_rule', 'coverage_summary',
                       'account_value_rule', 'exclusions'}

        for i, pattern in enumerate(pattern_list):
            if not pattern:
                continue

            # 法规条款需要动态构建正则（按条款号）
            if field_key == 'article_content' and domain == 'regulatory':
                continue  # 条款内容在 extract_article() 单独处理

            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if not match:
                continue

            # 提取值 —— 根据字段类型做后处理
            value = self._normalize_value(field_key, domain, match)
            if value is None:
                continue

            # 规则类字段的质量过滤
            if field_key in rule_fields:
                text_val = value if isinstance(value, str) else str(value)
                # 丢弃过短匹配（<20字符）
                if len(text_val) < 20:
                    continue
                # 丢弃目录行（含连续点+页码编号）
                if re.search(r'\.{4,}\s*\d+', text_val) and len(text_val) < 100:
                    continue
                # 丢弃纯目录引用（大量 数字.数字 模式，目录密度>30%）
                toc_lines = re.findall(r'\d+\.\d+\s+\S+', text_val)
                total_lines = max(text_val.count('\n'), 1)
                if len(toc_lines) > total_lines * 0.3 and len(text_val) < 200:
                    continue
                # 丢弃以单个短词开头，紧跟TOC编号行的匹配 (如 "额\n2.我们不保什么..." / "限制\n4.如何支付...")
                if re.match(r'^[^\n]{1,5}\n\s*(?:\d+[\.、]|第[一二三四五六七八九十\d]+[章节条])', text_val):
                    continue

            return value

        return None

    # ================================================================
    # 特殊处理：条款内容提取
    # ================================================================
    def extract_article(self, full_text: str, article_num: str) -> Optional[str]:
        """
        按条款号提取法规条款全文。

        Args:
            full_text: 法规全文
            article_num: 如 '第八条' 或 '第8条'

        Returns:
            条款内容（≤600字符）
        """
        # 构建动态正则
        pattern = re.compile(
            rf'{re.escape(article_num)}\s*((?:(?!第[一二三四五六七八九十百千\d]+条).)*)',
            re.DOTALL
        )
        match = pattern.search(full_text)
        if match:
            content = match.group(1).strip()
            return content[:600]
        return None

    def extract_all_articles(self, full_text: str) -> Dict[str, str]:
        """
        提取所有条款 → {条款号: 内容}。
        用于需要批量比对条款的题目。
        """
        articles = {}
        pattern = re.compile(
            r'第\s*([一二三四五六七八九十百千\d]+)\s*条\s*((?:(?!第[一二三四五六七八九十百千\d]+条).)*)',
            re.DOTALL
        )
        for m in pattern.finditer(full_text):
            num = '第' + m.group(1) + '条'
            content = m.group(2).strip()[:600]
            articles[num] = content
        return articles

    # ================================================================
    # 数值归一化
    # ================================================================
    def _normalize_value(self, field_key: str, domain: str,
                         match: re.Match) -> Any:
        """归一化提取值：字符串 or {'raw', 'value', 'unit'}"""
        # 数值型字段
        numeric_fields = {
            'issue_size', 'revenue', 'net_profit', 'total_assets',
            'total_liabilities', 'net_assets', 'market_size',
        }
        ratio_fields = {
            'asset_liability_ratio', 'payout_ratio', 'coupon_rate',
            'growth_rate',
        }

        if field_key in numeric_fields and match.lastindex and match.lastindex >= 2:
            # 有数字+单位的模式: group(1)=数字, group(2)=单位
            try:
                num = float(match.group(1).replace(',', ''))
                unit = match.group(2) if match.lastindex >= 2 else ''
                multiplier = {'亿': 1e8, '万': 1e4, '千': 1e3, '百': 1e2}.get(unit, 1)
                return {
                    'raw': match.group().strip(),
                    'value': num * multiplier,
                    'unit': '元',
                }
            except (ValueError, IndexError):
                pass

        if field_key in ratio_fields:
            try:
                val = float(match.group(1).replace(',', ''))
                return {
                    'raw': match.group().strip(),
                    'value': val,
                    'unit': '%',
                }
            except (ValueError, IndexError):
                pass

        # 默认：返回第一捕获组的字符串
        if match.lastindex and match.lastindex >= 1:
            raw = match.group(1).strip()
            if len(raw) < 200:
                return raw
            return raw[:200]

        return match.group().strip()[:200]


# ================================================================
# 测试
# ================================================================
if __name__ == '__main__':
    extractor = FieldExtractor()

    # 模拟一段合同文本
    contract_text = """
    发行人：广东省广晟控股集团有限公司
    住所：广东省广州市天河区珠江新城路17号广晟国际大厦50-58楼
    面向专业投资者公开发行2026年科技创新公司债券（第一期）募集说明书

    本期债券发行金额：不超过10亿元（含10亿元）
    债券期限：5年期
    主体信用评级：AAA
    牵头主承销商/簿记管理人/债券受托管理人：中信证券股份有限公司
    联席主承销商：国泰君安证券股份有限公司、海通证券股份有限公司
    担保方式：无担保
    票面利率：2.95%

    发行人主体信用评级为AAA，评级展望稳定。
    """

    fields = extractor.extract_fields(
        contract_text, 'financial_contracts',
        ['issuer_name', 'credit_rating', 'issue_size', 'bond_term',
         'lead_underwriter', 'bond_trustee', 'guarantee_type', 'coupon_rate']
    )

    print("金融合同字段提取结果:")
    for k, v in fields.items():
        print(f"  {k}: {v}")

    # 模拟财报文本
    report_text = """
    比亚迪股份有限公司 2024年年度报告
    2024年度，公司实现营业收入7771亿元，同比增长29.1%
    净利润为402.5亿元，同比增长34.0%
    总资产7834亿元，总负债5847亿元
    净资产1987亿元
    资产负债率74.6%
    审计意见：标准无保留意见
    """

    report_fields = extractor.extract_fields(
        report_text, 'financial_reports',
        ['company', 'fiscal_year', 'revenue', 'net_profit',
         'total_assets', 'total_liabilities', 'net_assets',
         'asset_liability_ratio', 'audit_opinion']
    )

    print("\n财务报告字段提取结果:")
    for k, v in report_fields.items():
        print(f"  {k}: {v}")
