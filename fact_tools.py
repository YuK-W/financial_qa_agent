# fact_tools.py
"""
工具注册层 — 把 FactStore 的查询能力包装为可按需调用的"工具"

每个工具是纯函数，输入参数 → 返回结构化结果。
Tools 会被 Agent 在构建 Prompt 前调用（不消耗 API Token）。

工具分类:
  通用:  search_entity, get_doc_facts
  合同:  get_bond_terms, get_intermediary, check_guarantee
  财报:  get_financial_metric, compare_financials
  保险:  get_coverage, get_exclusions, calculate_cash_value
  法规:  get_clause, check_compliance, get_effective_date
  研报:  get_market_data, get_company_forecast
"""
import re
from typing import Dict, Any, List, Optional, Tuple
from fact_store import get_fact_store


class FactTools:
    """结构化事实查询工具集"""

    def __init__(self, store=None):
        self.store = store or get_fact_store()

    # ================================================================
    # 工具路由 — 根据题目自动规划需要调用的工具
    # ================================================================
    def plan_and_execute(self, question_data: Dict) -> Dict[str, Any]:
        """
        分析题目 → 自动调用相关工具 → 返回结构化事实集合。

        这是核心方法，替代原来的 evidence retrieval 中的原始文本。
        """
        domain = question_data.get('domain', 'financial_contracts')
        question = question_data.get('question', '')
        options = question_data.get('options', {})
        doc_ids = question_data.get('doc_ids', [])
        answer_format = question_data.get('answer_format', 'mcq')

        results = {
            'domain': domain,
            'structured_facts': '',
            'fact_blocks': [],       # 各工具返回的事实块
            'warnings': [],          # 证据不足的警告
        }

        # 先获取基本文档事实
        doc_facts = {}
        for doc_id in doc_ids:
            facts = self.store.get_fact(doc_id)
            if facts:
                doc_facts[doc_id] = facts
            else:
                results['warnings'].append(f"文档 {doc_id} 无结构化事实，需回退到原始检索")

        if not doc_facts:
            results['warnings'].append("所有文档均无结构化事实")
            return results

        # 根据领域+问题关键词规划工具调用
        tool_plan = self._plan_tools(domain, question, options)

        for tool_name, tool_params in tool_plan:
            try:
                result = self._execute(tool_name, tool_params, doc_facts, question, options)
                if result:
                    results['fact_blocks'].append({
                        'tool': tool_name,
                        'params': tool_params,
                        'result': result,
                    })
            except Exception as e:
                results['warnings'].append(f"工具 {tool_name} 执行失败: {e}")

        # 格式化为 Prompt 可用文本
        results['structured_facts'] = self._format_fact_blocks(
            results['fact_blocks'], doc_facts, max_chars=2000
        )

        return results

    # ================================================================
    # 工具规划引擎
    # ================================================================
    def _plan_tools(self, domain: str, question: str,
                    options: Dict[str, str]) -> List[Tuple[str, Dict]]:
        """
        根据领域+问题关键词，自动推断需要调用哪些工具。

        返回: [(tool_name, params_dict), ...]
        """
        plan = []

        # === 通用工具：搜索选项中的关键实体 ===
        all_text = question + ' '.join(options.values())
        # 提取公司名
        companies = re.findall(r'([一-龥]{2,12}(?:集团|股份|有限|公司|科技|汽车|银行))', all_text)
        # 提取法规引用
        reg_refs = re.findall(r'《([^》]{4,60})》', all_text)
        # 提取条款号
        article_refs = re.findall(r'第\s*([一二三四五六七八九十百千\d]+)\s*条', all_text)

        # === 领域专用工具 ===
        if domain == 'financial_contracts':
            plan.append(('get_bond_terms', {}))
            if any(kw in all_text for kw in ['主承销', '承销商', '受托管理', '评级机构', '律师事务所']):
                plan.append(('get_intermediary', {}))
            if any(kw in all_text for kw in ['担保', '保证', '抵押', '质押']):
                plan.append(('check_guarantee', {}))
            if any(kw in all_text for kw in ['回售', '赎回', '违约', '交叉']):
                plan.append(('get_special_clauses', {}))

        elif domain == 'financial_reports':
            for company in companies[:4]:
                if any(kw in all_text for kw in ['营收', '收入', '利润', '净利', '资产', '负债']):
                    plan.append(('get_financial_metric', {'company': company}))
            if len(companies) >= 2:
                plan.append(('compare_financials', {
                    'company_a': companies[0], 'company_b': companies[1]
                }))
            if any(kw in all_text for kw in ['审计', '意见', '会计']):
                plan.append(('get_audit_opinion', {}))

        elif domain == 'insurance':
            plan.append(('get_coverage', {}))
            if any(kw in all_text for kw in ['赔付', '给付', '理赔', '保险金', '赔偿']):
                plan.append(('get_claim_rules', {}))
            if any(kw in all_text for kw in ['免除', '不赔', '不承担', '免责']):
                plan.append(('get_exclusions', {}))
            if any(kw in all_text for kw in ['现金价值', '退保', '缴费', '保险费']):
                plan.append(('calculate_cash_value', {}))
            if any(kw in all_text for kw in ['等待期', '生效']):
                plan.append(('get_waiting_period', {}))

        elif domain == 'regulatory':
            for reg_ref in reg_refs[:3]:
                plan.append(('get_clause', {'regulation': reg_ref}))
            for art_ref in article_refs[:5]:
                plan.append(('get_clause', {'article_num': f'第{art_ref}条'}))
            if any(kw in all_text for kw in ['应当', '可以', '不得', '必须']):
                plan.append(('check_compliance', {}))
            if any(kw in all_text for kw in ['施行', '生效', '日期', '发布']):
                plan.append(('get_effective_date', {}))

        elif domain == 'research':
            if any(kw in all_text for kw in ['规模', '市场', '增速', '预计', '预测']):
                plan.append(('get_market_data', {}))
            if any(kw in all_text for kw in ['营收', '利润', '增速', '同比']):
                plan.append(('get_company_forecast', {}))
            if any(kw in all_text for kw in ['评级', '买入', '增持']):
                plan.append(('get_investment_rating', {}))

        # 去重
        seen = set()
        unique_plan = []
        for tool_name, params in plan:
            key = (tool_name, tuple(sorted(params.items())))
            if key not in seen:
                seen.add(key)
                unique_plan.append((tool_name, params))

        return unique_plan

    # ================================================================
    # 工具实现
    # ================================================================
    def _execute(self, tool_name: str, params: Dict,
                 doc_facts: Dict[str, Dict], question: str,
                 options: Dict[str, str]) -> Optional[Dict]:
        """执行单个工具调用"""

        # 合并所有文档事实为一个搜索空间
        all_facts = list(doc_facts.values())

        if tool_name == 'get_bond_terms':
            return self._tool_get_bond_terms(all_facts)
        elif tool_name == 'get_intermediary':
            return self._tool_get_intermediary(all_facts)
        elif tool_name == 'check_guarantee':
            return self._tool_check_guarantee(all_facts)
        elif tool_name == 'get_special_clauses':
            return self._tool_get_special_clauses(all_facts)
        elif tool_name == 'get_financial_metric':
            return self._tool_get_financial_metric(all_facts, params.get('company', ''))
        elif tool_name == 'compare_financials':
            return self._tool_compare_financials(params.get('company_a', ''),
                                                  params.get('company_b', ''))
        elif tool_name == 'get_audit_opinion':
            return self._tool_get_audit_opinion(all_facts)
        elif tool_name == 'get_coverage':
            return self._tool_get_coverage(all_facts)
        elif tool_name == 'get_claim_rules':
            return self._tool_get_claim_rules(all_facts)
        elif tool_name == 'get_exclusions':
            return self._tool_get_exclusions(all_facts)
        elif tool_name == 'calculate_cash_value':
            return self._tool_calculate_cash_value(all_facts)
        elif tool_name == 'get_waiting_period':
            return self._tool_get_waiting_period(all_facts)
        elif tool_name == 'get_clause':
            return self._tool_get_clause(params.get('regulation', ''),
                                          params.get('article_num', ''))
        elif tool_name == 'check_compliance':
            return self._tool_check_compliance(all_facts, question, options)
        elif tool_name == 'get_effective_date':
            return self._tool_get_effective_date(all_facts)
        elif tool_name == 'get_market_data':
            return self._tool_get_market_data(all_facts)
        elif tool_name == 'get_company_forecast':
            return self._tool_get_company_forecast(all_facts)
        elif tool_name == 'get_investment_rating':
            return self._tool_get_investment_rating(all_facts)
        else:
            return None

    # ---- 金融合同工具 ----
    def _tool_get_bond_terms(self, facts_list: List[Dict]) -> Dict:
        """提取债券发行要素"""
        result = {}
        for f in facts_list:
            if f.get('domain') != 'financial_contracts':
                continue
            for key in ('issuer_name', 'credit_rating', 'issue_size',
                        'bond_term', 'coupon_rate', 'guarantee_type'):
                if key in f and key not in result:
                    result[key] = f[key]
        return result

    def _tool_get_intermediary(self, facts_list: List[Dict]) -> Dict:
        """提取中介机构信息"""
        result = {}
        for f in facts_list:
            if f.get('domain') != 'financial_contracts':
                continue
            if 'lead_underwriter' in f:
                result['lead_underwriter'] = f['lead_underwriter']
            if 'bond_trustee' in f:
                result['bond_trustee'] = f['bond_trustee']
        return result

    def _tool_check_guarantee(self, facts_list: List[Dict]) -> Dict:
        """检查担保安排"""
        for f in facts_list:
            if f.get('domain') == 'financial_contracts' and 'guarantee_type' in f:
                return {'guarantee_type': f['guarantee_type']}
        return {'guarantee_type': '未明确'}

    def _tool_get_special_clauses(self, facts_list: List[Dict]) -> Dict:
        """提取特殊条款"""
        for f in facts_list:
            if 'special_clauses' in f:
                return {'special_clauses': f['special_clauses']}
        return {}

    # ---- 财务报告工具 ----
    def _tool_get_financial_metric(self, facts_list: List[Dict], company: str = '') -> Dict:
        """获取财务指标"""
        result = {}
        for f in facts_list:
            if f.get('domain') != 'financial_reports':
                continue
            if company and company not in f.get('company', ''):
                continue
            result[f.get('doc_id', '')] = {
                'company': f.get('company'),
                'year': f.get('fiscal_year'),
                'metrics': f.get('metrics', {}),
                'asset_liability_ratio': f.get('asset_liability_ratio'),
            }
        return result

    def _tool_compare_financials(self, company_a: str, company_b: str) -> Optional[Dict]:
        """跨公司财务对比"""
        return self.store.compare_financials(company_a, company_b, '营业收入')

    def _tool_get_audit_opinion(self, facts_list: List[Dict]) -> Dict:
        """获取审计意见"""
        for f in facts_list:
            if f.get('domain') == 'financial_reports' and 'audit_opinion' in f:
                return {'audit_opinion': f['audit_opinion']}
        return {}

    # ---- 保险工具 ----
    def _tool_get_coverage(self, facts_list: List[Dict]) -> Dict:
        """获取保障范围"""
        for f in facts_list:
            if f.get('domain') == 'insurance':
                return {
                    'product_name': f.get('product_name', ''),
                    'company': f.get('company', ''),
                    'coverage_summary': f.get('coverage_summary', '')[:300],
                }
        return {}

    def _tool_get_claim_rules(self, facts_list: List[Dict]) -> Dict:
        """获取赔付规则"""
        for f in facts_list:
            if f.get('domain') == 'insurance':
                return {
                    'payout_ratios': f.get('payout_ratios', []),
                    'insured_amount_info': f.get('insured_amount_info', '')[:300],
                }
        return {}

    def _tool_get_exclusions(self, facts_list: List[Dict]) -> Dict:
        """获取责任免除"""
        for f in facts_list:
            if f.get('domain') == 'insurance':
                return {
                    'exclusions': f.get('exclusions', []),
                    'exclusions_raw': f.get('exclusions_raw', '')[:300],
                }
        return {}

    def _tool_calculate_cash_value(self, facts_list: List[Dict]) -> Dict:
        """获取现金价值规则"""
        for f in facts_list:
            if f.get('domain') == 'insurance' and 'cash_value_rule' in f:
                return {'cash_value_rule': f['cash_value_rule']}
        return {}

    def _tool_get_waiting_period(self, facts_list: List[Dict]) -> Dict:
        """获取等待期"""
        for f in facts_list:
            if f.get('domain') == 'insurance' and 'waiting_period' in f:
                return {'waiting_period': f['waiting_period']}
        return {}

    # ---- 监管法规工具 ----
    def _tool_get_clause(self, regulation: str = '', article_num: str = '') -> Optional[Dict]:
        """获取法规条款"""
        return self.store.get_clause(regulation, article_num)

    def _tool_check_compliance(self, facts_list: List[Dict], question: str,
                                options: Dict[str, str]) -> Dict:
        """合规性检查：提取所有条款的效力等级"""
        result = {'mandatory': [], 'permissive': [], 'prohibitive': []}
        for f in facts_list:
            if f.get('domain') != 'regulatory':
                continue
            for art_name, art_info in f.get('articles', {}).items():
                mod = art_info.get('modality')
                if mod == 'mandatory':
                    result['mandatory'].append(f"{art_name}: {art_info['content'][:100]}")
                elif mod == 'permissive':
                    result['permissive'].append(f"{art_name}: {art_info['content'][:100]}")
                elif mod == 'prohibitive':
                    result['prohibitive'].append(f"{art_name}: {art_info['content'][:100]}")
        return result

    def _tool_get_effective_date(self, facts_list: List[Dict]) -> Dict:
        """获取法规施行日期"""
        for f in facts_list:
            if f.get('domain') == 'regulatory' and 'effective_date' in f:
                return {
                    'title': f.get('title', ''),
                    'effective_date': f['effective_date'],
                    'document_number': f.get('document_number', ''),
                }
        return {}

    # ---- 研究报告工具 ----
    def _tool_get_market_data(self, facts_list: List[Dict]) -> Dict:
        """获取市场数据"""
        result = {}
        for f in facts_list:
            if f.get('domain') == 'research':
                result[f.get('doc_id', '')] = f.get('market_data', [])[:10]
        return result

    def _tool_get_company_forecast(self, facts_list: List[Dict]) -> Dict:
        """获取公司预测数据"""
        result = {}
        for f in facts_list:
            if f.get('domain') == 'research':
                result[f.get('doc_id', '')] = f.get('company_data', [])[:10]
        return result

    def _tool_get_investment_rating(self, facts_list: List[Dict]) -> Dict:
        """获取投资评级"""
        for f in facts_list:
            if f.get('domain') == 'research':
                for md in f.get('market_data', []):
                    if '评级' in md.get('entity', ''):
                        return {'rating': md}
        return {}

    # ================================================================
    # 格式化 — 将工具返回的事实块组装为 Prompt 可用文本
    # ================================================================
    def _format_fact_blocks(self, fact_blocks: List[Dict],
                             doc_facts: Dict[str, Dict],
                             max_chars: int = 2000) -> str:
        """将事实块格式化为 Markdown 文本"""
        parts = []
        total_chars = 0

        # 首先用 store 的标准格式化
        doc_ids = list(doc_facts.keys())
        store_text = self.store.format_for_prompt(doc_ids, max_chars=max_chars // 2)
        if store_text and store_text != "(无结构化事实)":
            parts.append(store_text)
            total_chars += len(store_text)

        # 然后追加工具查询结果
        for block in fact_blocks:
            tool_name = block.get('tool', '')
            result = block.get('result', {})
            if not result:
                continue

            text = self._format_single_result(tool_name, result)
            if total_chars + len(text) > max_chars:
                parts.append("\n...(事实过多，已截断)")
                break
            parts.append(text)
            total_chars += len(text)

        return '\n'.join(parts) if parts else "(无结构化事实)"

    def _format_single_result(self, tool_name: str, result: Dict) -> str:
        """格式化单个工具结果"""
        if not result:
            return ''

        if tool_name == 'get_bond_terms':
            lines = ['\n### [债券发行要素]']
            for k, v in result.items():
                lines.append(f"- **{k}**: {v}")
            return '\n'.join(lines)

        elif tool_name == 'get_intermediary':
            lines = ['\n### [中介] 中介机构']
            for k, v in result.items():
                if isinstance(v, list):
                    lines.append(f"- **{k}**: {', '.join(v)}")
                else:
                    lines.append(f"- **{k}**: {v}")
            return '\n'.join(lines)

        elif tool_name == 'check_guarantee':
            return f"\n### [担保] 担保方式\n{result.get('guarantee_type', '未明确')}"

        elif tool_name == 'get_financial_metric':
            lines = ['\n### [财务] 财务指标']
            for doc_id, data in result.items():
                company = data.get('company', doc_id)
                year = data.get('year', '')
                lines.append(f"\n**{company}** ({year}):")
                for metric_name, metric_val in data.get('metrics', {}).items():
                    display = metric_val.get('display', str(metric_val.get('value', '')))
                    lines.append(f"  - {metric_name}: {display}")
            return '\n'.join(lines)

        elif tool_name == 'compare_financials':
            if result:
                lines = ['\n### [法规] 财务对比']
                lines.append(f"指标: {result.get('metric', '')}")
                ca = result.get('company_a', {})
                cb = result.get('company_b', {})
                lines.append(f"- {ca.get('name', 'A')}: {ca.get('value', 'N/A')}")
                lines.append(f"- {cb.get('name', 'B')}: {cb.get('value', 'N/A')}")
                lines.append(f"- 结论: {result.get('comparison', 'N/A')}")
                return '\n'.join(lines)

        elif tool_name in ('get_coverage', 'get_exclusions', 'calculate_cash_value',
                           'get_claim_rules', 'get_waiting_period'):
            lines = [f'\n### [保险] {tool_name}']
            for k, v in result.items():
                if isinstance(v, list):
                    lines.append(f"- **{k}**:")
                    for item in v[:8]:
                        lines.append(f"  - {str(item)[:200]}")
                else:
                    lines.append(f"- **{k}**: {str(v)[:300]}")
            return '\n'.join(lines)

        elif tool_name == 'get_clause':
            if result:
                lines = ['\n### [法规] 法条']
                lines.append(f"法规: {result.get('regulation', '')}")
                lines.append(f"条款: {result.get('article', '')}")
                mod = result.get('modality', '')
                mod_label = {'mandatory': '【强制义务】', 'permissive': '【选择性权利】',
                            'prohibitive': '【禁止性规定】'}.get(mod, '')
                lines.append(f"效力: {mod_label}")
                lines.append(f"内容: {result.get('content', '')[:500]}")
                return '\n'.join(lines)

        elif tool_name == 'check_compliance':
            lines = ['\n### [法规] 合规分析']
            for mod_type, items in result.items():
                if items:
                    label = {'mandatory': '强制义务(应当)', 'permissive': '可选权利(可以)',
                            'prohibitive': '禁止规定(不得)'}.get(mod_type, mod_type)
                    lines.append(f"\n**{label}**:")
                    for item in items[:5]:
                        lines.append(f"  - {item[:150]}")
            return '\n'.join(lines)

        elif tool_name == 'get_effective_date':
            return (f"\n### [时效] 法规时效\n"
                    f"- 法规: {result.get('title', '')}\n"
                    f"- 文号: {result.get('document_number', '')}\n"
                    f"- 施行日期: {result.get('effective_date', '')}")

        # 通用兜底
        return f'\n### {tool_name}\n{str(result)[:400]}'


# ================================================================
# 便捷函数
# ================================================================
_tools_instance: Optional[FactTools] = None


def get_tools() -> FactTools:
    """获取全局单例 FactTools"""
    global _tools_instance
    if _tools_instance is None:
        _tools_instance = FactTools()
    return _tools_instance


# ================================================================
# 测试
# ================================================================
if __name__ == '__main__':
    print("=" * 60)
    print("FactTools 测试")
    print("=" * 60)

    tools = FactTools()

    # 模拟一道金融合同题目
    test_q = {
        'domain': 'financial_contracts',
        'question': '发行人的主体信用评级是什么？发行规模不超过多少？',
        'options': {'A': 'AAA，不超过50亿元', 'B': 'AAA，不超过10亿元',
                    'C': 'AA+，不超过50亿元', 'D': 'AA+，不超过10亿元'},
        'doc_ids': ['text01', 'text02'],
        'answer_format': 'mcq',
    }

    result = tools.plan_and_execute(test_q)
    print(f"\n  Warnings: {result['warnings']}")
    print(f"\n  Structured Facts (for Prompt):")
    print(result['structured_facts'][:1500])

    print("\n✅ fact_tools.py — 工具层就绪")
