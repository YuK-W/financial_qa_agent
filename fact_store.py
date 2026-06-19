# fact_store.py
"""
事实存储与查询层 — 轻量级结构化事实数据库

功能:
  1. build(): 从 raw 文档批量提取事实，存入 data/facts/{domain}/{doc_id}.facts.json
  2. load():  加载全部或指定领域的事实到内存
  3. query(): 按领域/实体名/指标名/条款号等维度查询事实
  4. 增量更新: 检测 PDF 修改时间 → 仅重建变更文件

使用方式:
    store = FactStore()
    store.build(force=False)           # 首次运行：提取并存储
    result = store.query('financial_contracts', entity='广东省广晟控股集团')
"""
import os
import re
import json
import time
from typing import Dict, Any, List, Optional
from collections import defaultdict


class FactStore:
    """结构化事实数据库 — 内存索引 + JSON 持久化"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = os.path.dirname(os.path.abspath(__file__))
        self.project_root = project_root
        self.facts_dir = os.path.join(project_root, "data", "facts")
        self.raw_dir = os.path.join(project_root, "data", "public_dataset_upload", "raw")

        # 内存索引
        self._facts: Dict[str, Dict] = {}          # doc_id → facts dict
        self._by_entity: Dict[str, List[str]] = defaultdict(list)  # entity_name → [doc_ids]
        self._by_domain: Dict[str, List[str]] = defaultdict(list)  # domain → [doc_ids]
        self._loaded = False

    # 事实提取最多读取的 PDF 页数（关键信息在前10页）
    MAX_EXTRACT_PAGES = 10

    # ================================================================
    # 构建
    # ================================================================
    def build(self, domain: str = None, force: bool = False) -> int:
        """
        批量提取所有文档的事实并存储到 JSON 文件。
        仅处理缺失/过时的 .facts.json。

        Args:
            domain: 只构建指定领域(None=全部)
            force: True=强制重建全部

        Returns:
            构建的文档数
        """
        from fact_extractor import FactExtractor

        domains = [domain] if domain else ['financial_contracts', 'financial_reports',
                                            'insurance', 'regulatory', 'research']
        built_count = 0

        for dom in domains:
            raw_path = os.path.join(self.raw_dir, dom)
            if not os.path.exists(raw_path):
                print(f"  [跳过] raw目录不存在: {raw_path}")
                continue

            facts_path = os.path.join(self.facts_dir, dom)
            os.makedirs(facts_path, exist_ok=True)

            # 收集该领域所有文件
            files = self._list_doc_files(raw_path, dom)
            print(f"  [{dom}] 发现 {len(files)} 个文档文件")

            for file_path in files:
                doc_id = os.path.splitext(os.path.basename(file_path))[0]
                out_path = os.path.join(facts_path, f"{doc_id}.facts.json")

                # 增量检测
                if not force and os.path.exists(out_path):
                    src_mtime = os.path.getmtime(file_path)
                    out_mtime = os.path.getmtime(out_path)
                    if out_mtime >= src_mtime:
                        continue  # 输出比源文件新，跳过

                # 提取
                text = self._read_file(file_path)
                if not text:
                    continue

                facts = FactExtractor.extract(text, doc_id, dom)
                facts['_extracted_at'] = time.time()
                facts['_source_file'] = os.path.basename(file_path)

                # 写入
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(facts, f, ensure_ascii=False, indent=2)

                built_count += 1
                if built_count % 20 == 0:
                    print(f"    已构建 {built_count} 个...")

        print(f"  构建完成: {built_count} 个文档 (新增/更新)")
        if built_count > 0:
            self.load()  # 重建后自动重新加载
        return built_count

    # ================================================================
    # 加载
    # ================================================================
    def load(self, domain: str = None) -> int:
        """
        加载 .facts.json 文件到内存索引。

        Args:
            domain: 只加载指定领域(None=全部)

        Returns:
            加载的文档数
        """
        self._facts.clear()
        self._by_entity.clear()
        self._by_domain.clear()

        domains = [domain] if domain else ['financial_contracts', 'financial_reports',
                                            'insurance', 'regulatory', 'research']
        count = 0

        for dom in domains:
            facts_path = os.path.join(self.facts_dir, dom)
            if not os.path.exists(facts_path):
                continue

            for fname in os.listdir(facts_path):
                if not fname.endswith('.facts.json'):
                    continue
                doc_id = fname.replace('.facts.json', '')
                file_path = os.path.join(facts_path, fname)

                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        facts = json.load(f)
                except (json.JSONDecodeError, IOError) as e:
                    print(f"  [警告] 加载失败 {fname}: {e}")
                    continue

                facts['doc_id'] = doc_id
                facts['domain'] = dom
                self._facts[doc_id] = facts
                self._by_domain[dom].append(doc_id)
                count += 1

                # 索引实体名
                self._index_entity(facts, doc_id)

        self._loaded = True
        print(f"  FactStore 加载完成: {count} 个文档事实")
        return count

    # ================================================================
    # 查询 API — 按需取用事实
    # ================================================================
    def get_fact(self, doc_id: str) -> Optional[Dict]:
        """获取指定文档的全部事实"""
        return self._facts.get(doc_id)

    def query(self, domain: str = None, **filters) -> List[Dict]:
        """
        灵活查询事实。

        示例:
          store.query('financial_contracts', issuer_name='广东省广晟')
          store.query('regulatory', article='第8条')
          store.query(entity='比亚迪')
          store.query('financial_reports', metric='营业收入')
        """
        results = []

        # 确定搜索范围
        if domain:
            doc_ids = self._by_domain.get(domain, [])
        else:
            doc_ids = list(self._facts.keys())

        for doc_id in doc_ids:
            facts = self._facts.get(doc_id)
            if not facts:
                continue

            # 实体过滤
            if 'entity' in filters:
                entity = filters['entity']
                # 在 issuer_name, company, title, product_name, entities 中搜索
                matched = False
                for key in ('issuer_name', 'company', 'title', 'product_name', 'entities'):
                    val = facts.get(key)
                    if val:
                        if isinstance(val, list):
                            if any(entity in v for v in val):
                                matched = True; break
                        elif entity in str(val):
                            matched = True; break
                if not matched and entity not in str(facts):
                    continue

            # 条款过滤
            if 'article' in filters:
                articles = facts.get('articles', {})
                article_key = filters['article']
                if article_key in articles:
                    results.append({
                        'doc_id': doc_id,
                        'domain': facts.get('domain', ''),
                        'article': articles[article_key],
                    })
                    continue  # 条款查询直接返回

            # 指标过滤
            if 'metric' in filters:
                metrics = facts.get('metrics', {})
                metric_name = filters['metric']
                if metric_name in metrics:
                    results.append({
                        'doc_id': doc_id,
                        'domain': facts.get('domain', ''),
                        'company': facts.get('company', ''),
                        'fiscal_year': facts.get('fiscal_year'),
                        'metric': {metric_name: metrics[metric_name]},
                    })
                    continue

            # 通用：返回整个 fact dict（最多 20 个）
            results.append(facts)

        return results[:20]

    def search_entity(self, entity_name: str, domain: str = None) -> List[Dict]:
        """搜索实体名，返回最匹配的文档事实"""
        # 精确匹配优先
        doc_ids = self._by_entity.get(entity_name, [])

        if not doc_ids:
            # 模糊匹配
            for doc_id, facts in self._facts.items():
                if domain and facts.get('domain') != domain:
                    continue
                text = json.dumps(facts, ensure_ascii=False)
                if entity_name in text:
                    doc_ids.append(doc_id)

        results = []
        for doc_id in doc_ids[:10]:
            facts = self._facts.get(doc_id)
            if facts:
                results.append(facts)
        return results

    def get_financial_metric(self, company: str, metric: str, year: int = None) -> Optional[Dict]:
        """获取指定公司/年份的财务指标"""
        for doc_id, facts in self._facts.items():
            if facts.get('domain') != 'financial_reports':
                continue
            fact_company = facts.get('company', '')
            fact_year = facts.get('fiscal_year')
            if company not in fact_company:
                continue
            if year and fact_year and fact_year != year:
                continue
            metrics = facts.get('metrics', {})
            if metric in metrics:
                return {
                    'doc_id': doc_id,
                    'company': fact_company,
                    'year': fact_year,
                    'metric': metric,
                    'value': metrics[metric],
                }
        return None

    def compare_financials(self, company_a: str, company_b: str,
                           metric: str, year: int = None) -> Optional[Dict]:
        """对比两家公司的同一财务指标"""
        a = self.get_financial_metric(company_a, metric, year)
        b = self.get_financial_metric(company_b, metric, year)
        if a and b:
            val_a = a['value'].get('value') if isinstance(a['value'], dict) else a['value']
            val_b = b['value'].get('value') if isinstance(b['value'], dict) else b['value']
            return {
                'company_a': {'name': company_a, 'value': val_a, 'doc_id': a['doc_id']},
                'company_b': {'name': company_b, 'value': val_b, 'doc_id': b['doc_id']},
                'metric': metric,
                'comparison': 'A > B' if val_a > val_b else ('A < B' if val_a < val_b else 'A ≈ B'),
            }
        return None

    def get_clause(self, regulation_title: str, article_num: str) -> Optional[Dict]:
        """获取法规条款"""
        for doc_id, facts in self._facts.items():
            if facts.get('domain') != 'regulatory':
                continue
            if regulation_title not in facts.get('title', ''):
                continue
            articles = facts.get('articles', {})
            if article_num in articles:
                return {
                    'regulation': facts.get('title'),
                    'article': article_num,
                    'content': articles[article_num].get('content'),
                    'modality': articles[article_num].get('modality'),
                }
        # 不指定法规名时，在所有法规中搜索条款
        if not regulation_title:
            for doc_id, facts in self._facts.items():
                if facts.get('domain') != 'regulatory':
                    continue
                articles = facts.get('articles', {})
                if article_num in articles:
                    return {
                        'regulation': facts.get('title'),
                        'article': article_num,
                        'content': articles[article_num].get('content'),
                        'modality': articles[article_num].get('modality'),
                    }
        return None

    def get_market_data(self, indicator: str = None, year: int = None) -> List[Dict]:
        """获取研报中的市场数据"""
        results = []
        for doc_id, facts in self._facts.items():
            if facts.get('domain') != 'research':
                continue
            market_data = facts.get('market_data', [])
            for md in market_data:
                match = True
                if indicator and indicator not in md.get('entity', ''):
                    match = False
                if year and md.get('year') != year:
                    match = False
                if match:
                    results.append({'doc_id': doc_id, **md})
        return results[:20]

    def format_for_prompt(self, doc_ids: List[str], max_chars: int = 2000) -> str:
        """
        将指定文档的结构化事实格式化为 Prompt 中使用的 Markdown 表格文本。
        这是核心方法——替代原始 evidence 文本。

        Args:
            doc_ids: 需要格式化的文档 ID 列表
            max_chars: 输出文本最大字符数

        Returns:
            格式化的 Markdown 表格字符串
        """
        parts = []
        total_chars = 0

        for doc_id in doc_ids:
            facts = self._facts.get(doc_id)
            if not facts:
                continue

            domain = facts.get('domain', '')
            lines = [f"\n### {doc_id} — {self._domain_label(domain)}"]

            # 按领域格式化
            if domain == 'financial_contracts':
                rows = []
                if facts.get('issuer_name'):
                    rows.append(f"| 发行人 | {facts['issuer_name']} |")
                if facts.get('credit_rating'):
                    rows.append(f"| 主体信用评级 | {facts['credit_rating']} |")
                if facts.get('issue_size'):
                    rows.append(f"| 发行规模 | {facts['issue_size']} |")
                if facts.get('bond_term'):
                    rows.append(f"| 债券期限 | {facts['bond_term']} |")
                if facts.get('coupon_rate'):
                    rows.append(f"| 票面利率 | {facts['coupon_rate']} |")
                if facts.get('lead_underwriter'):
                    uw = ', '.join(facts['lead_underwriter'][:3])
                    rows.append(f"| 主承销商 | {uw} |")
                if facts.get('bond_trustee'):
                    rows.append(f"| 受托管理人 | {facts['bond_trustee']} |")
                if facts.get('guarantee_type'):
                    rows.append(f"| 担保方式 | {facts['guarantee_type']} |")
                if rows:
                    lines.append("| 项目 | 值 |")
                    lines.append("|------|-----|")
                    lines.extend(rows)

            elif domain == 'financial_reports':
                rows = []
                if facts.get('company'):
                    rows.append(f"| 公司 | {facts['company']} |")
                if facts.get('fiscal_year'):
                    rows.append(f"| 财年 | {facts['fiscal_year']} |")
                for metric_name, metric_val in facts.get('metrics', {}).items():
                    display = metric_val.get('display', str(metric_val.get('value', '')))
                    rows.append(f"| {metric_name} | {display} |")
                if facts.get('asset_liability_ratio'):
                    rows.append(f"| 资产负债率 | {facts['asset_liability_ratio']}% |")
                if facts.get('audit_opinion'):
                    rows.append(f"| 审计意见 | {facts['audit_opinion']} |")
                if rows:
                    lines.append("| 指标 | 值 |")
                    lines.append("|------|-----|")
                    lines.extend(rows)

            elif domain == 'insurance':
                rows = []
                if facts.get('product_name'):
                    rows.append(f"| 产品名称 | {facts['product_name']} |")
                if facts.get('company'):
                    rows.append(f"| 保险公司 | {facts['company']} |")
                if facts.get('waiting_period'):
                    rows.append(f"| 等待期 | {facts['waiting_period']} |")
                if facts.get('cash_value_rule'):
                    rows.append(f"| 现金价值规则 | {facts['cash_value_rule'][:100]} |")
                if facts.get('payout_ratios'):
                    rows.append(f"| 赔付比例 | {', '.join(str(r)+'%' for r in facts['payout_ratios'][:5])} |")
                if facts.get('coverage_summary'):
                    rows.append(f"| 保障范围 | {facts['coverage_summary'][:150]} |")
                if facts.get('exclusions'):
                    for exc in facts['exclusions'][:5]:
                        rows.append(f"| 免责条款 | {exc[:100]} |")
                if rows:
                    lines.append("| 项目 | 内容 |")
                    lines.append("|------|------|")
                    lines.extend(rows)

            elif domain == 'regulatory':
                rows = []
                if facts.get('title'):
                    rows.append(f"| 法规名称 | {facts['title']} |")
                if facts.get('issuing_bodies'):
                    rows.append(f"| 发布机构 | {', '.join(facts['issuing_bodies'])} |")
                if facts.get('document_number'):
                    rows.append(f"| 文号 | {facts['document_number']} |")
                if facts.get('effective_date'):
                    rows.append(f"| 施行日期 | {facts['effective_date']} |")
                if facts.get('article_count'):
                    rows.append(f"| 条款数 | {facts['article_count']} 条 |")
                if rows:
                    lines.append("| 项目 | 内容 |")
                    lines.append("|------|------|")
                    lines.extend(rows)
                # 条款详情（如特定条款被请求）
                articles = facts.get('articles', {})
                if articles:
                    lines.append("\n**关键条款:**")
                    for art_name, art_info in list(articles.items())[:5]:
                        mod = {'mandatory': '【强制】', 'permissive': '【可选】',
                               'prohibitive': '【禁止】'}.get(art_info.get('modality'), '')
                        lines.append(f"- **{art_name}** {mod}: {art_info['content'][:200]}")

            elif domain == 'research':
                rows = []
                if facts.get('title'):
                    rows.append(f"| 报告标题 | {facts['title']} |")
                if facts.get('institution'):
                    rows.append(f"| 研究机构 | {facts['institution']} |")
                for md in facts.get('market_data', [])[:8]:
                    rows.append(f"| {md.get('entity', '')} ({md.get('year', '')}) | "
                               f"{md.get('value_display', '')} [{md.get('type', '')}] |")
                for cd in facts.get('company_data', [])[:5]:
                    rows.append(f"| {cd.get('company', '')} ({cd.get('year', '')}) | "
                               f"{cd.get('metric_value', '')} |")
                if rows:
                    lines.append("| 指标 | 数值 |")
                    lines.append("|------|------|")
                    lines.extend(rows)

            block = '\n'.join(lines)
            if total_chars + len(block) > max_chars:
                break
            parts.append(block)
            total_chars += len(block)

        return '\n'.join(parts) if parts else "(无结构化事实)"

    # ================================================================
    # 统计
    # ================================================================
    def stats(self) -> Dict:
        """返回事实库统计信息"""
        return {
            'total_docs': len(self._facts),
            'by_domain': {d: len(ids) for d, ids in self._by_domain.items()},
            'total_entities_indexed': len(self._by_entity),
            'loaded': self._loaded,
        }

    # ================================================================
    # 内部方法
    # ================================================================
    def _list_doc_files(self, raw_path: str, domain: str) -> List[str]:
        """列出某领域下所有可解析文件"""
        files = []
        for root, dirs, filenames in os.walk(raw_path):
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext in ('.pdf', '.txt'):
                    files.append(os.path.join(root, fname))
        return files

    def _read_file(self, file_path: str, max_pages: int = None) -> str:
        """读取 PDF 或 TXT 文件文本（仅前 N 页，关键事实集中在前10页）"""
        if max_pages is None:
            max_pages = self.MAX_EXTRACT_PAGES
        try:
            if file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    pages = pdf.pages[:max_pages]
                    return ''.join((p.extract_text() or '') + '\n' for p in pages)
        except Exception as e:
            print(f"  [错误] 读取失败 {file_path}: {e}")
            return ''

    def _index_entity(self, facts: Dict, doc_id: str):
        """建立实体名→doc_id索引"""
        for key in ('issuer_name', 'company', 'product_name'):
            val = facts.get(key)
            if val and isinstance(val, str):
                self._by_entity[val].append(doc_id)

        for entity in facts.get('entities', []):
            if isinstance(entity, str):
                self._by_entity[entity].append(doc_id)

        # 金额标签也当实体
        for amt in facts.get('key_amounts', []):
            label = amt.get('label', '')
            if label and len(label) > 2:
                self._by_entity[label].append(doc_id)

    @staticmethod
    def _domain_label(domain: str) -> str:
        labels = {
            'financial_contracts': '金融合同',
            'financial_reports': '财务报告',
            'insurance': '保险条款',
            'regulatory': '监管法规',
            'research': '研究报告',
        }
        return labels.get(domain, domain)


# ================================================================
# 便捷函数
# ================================================================
_fact_store_instance: Optional[FactStore] = None


def get_fact_store() -> FactStore:
    """获取全局单例 FactStore"""
    global _fact_store_instance
    if _fact_store_instance is None:
        _fact_store_instance = FactStore()
        _fact_store_instance.load()
    return _fact_store_instance


# ================================================================
# CLI 入口
# ================================================================
if __name__ == '__main__':
    import sys

    store = FactStore()

    if len(sys.argv) > 1 and sys.argv[1] == 'build':
        print("构建事实库...")
        force = '--force' in sys.argv
        # domain 不能是 --force
        args = [a for a in sys.argv[2:] if not a.startswith('--')]
        domain = args[0] if args else None
        store.build(domain=domain, force=force)
    else:
        print("加载事实库...")
        store.load()
        s = store.stats()
        print(f"  总文档: {s['total_docs']}")
        print(f"  领域分布: {s['by_domain']}")
        print(f"  实体索引: {s['total_entities_indexed']}")
        print(f"  内存状态: {'已加载' if s['loaded'] else '未加载'}")
