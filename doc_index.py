# doc_index.py
"""
轻量文档索引 — 启动时 10 秒构建，替代 FactStore 的预处理

只做两件事:
  1. {doc_id → 文件路径} 映射表
  2. {实体名 → [doc_id]} 倒排索引（只读第一页）

用法:
    index = DocIndex()
    index.build()
    path = index.get_path("text01")
    docs = index.resolve_docs(domain, question, options)  # B榜
"""
import os
import re
from typing import Dict, List, Optional, Tuple


class DocIndex:
    """轻量文档索引：路径映射 + 实体倒排"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = os.path.dirname(os.path.abspath(__file__))
        self.project_root = project_root
        self.raw_dir = os.path.join(project_root, "data", "public_dataset_upload", "raw")

        # 核心数据结构
        self._path_map: Dict[str, str] = {}          # doc_id → 文件路径
        self._domain_map: Dict[str, str] = {}         # doc_id → domain
        self._title_map: Dict[str, str] = {}           # doc_id → 标题
        self._entity_index: Dict[str, List[str]] = {}  # 实体名 → [doc_id]
        self._built = False

    # ================================================================
    # 构建
    # ================================================================
    def build(self) -> int:
        """
        扫描 5 个领域目录，建立路径映射 + 实体索引。
        每个文档只读第一页（提取标题 + 关键实体名）。
        """
        domains = ['financial_contracts', 'financial_reports',
                    'insurance', 'regulatory', 'research']
        count = 0

        for domain in domains:
            raw_path = os.path.join(self.raw_dir, domain)
            if not os.path.exists(raw_path):
                continue

            for root, _dirs, filenames in os.walk(raw_path):
                for fname in filenames:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in ('.pdf', '.txt'):
                        continue

                    doc_id = os.path.splitext(fname)[0]
                    file_path = os.path.join(root, fname)

                    self._path_map[doc_id] = file_path
                    self._domain_map[doc_id] = domain
                    count += 1

                    # 读第一页，提取标题 + 实体
                    first_page = self._read_first_page(file_path)
                    if first_page:
                        title, entities = self._extract_metadata(first_page, domain)
                        if title:
                            self._title_map[doc_id] = title
                        for entity in entities:
                            if entity not in self._entity_index:
                                self._entity_index[entity] = []
                            if doc_id not in self._entity_index[entity]:
                                self._entity_index[entity].append(doc_id)

        self._built = True
        print(f"[DocIndex] 构建完成: {count} 个文档, "
              f"{len(self._entity_index)} 个实体索引条目")
        return count

    # ================================================================
    # 查询 API
    # ================================================================
    def get_path(self, doc_id: str) -> Optional[str]:
        """获取文档路径"""
        return self._path_map.get(doc_id)

    def get_domain(self, doc_id: str) -> str:
        """获取文档所属领域"""
        return self._domain_map.get(doc_id, '')

    def get_title(self, doc_id: str) -> str:
        """获取文档标题（从第一页提取）"""
        return self._title_map.get(doc_id, '')

    def resolve_docs(self, domain: str, question: str = '',
                     option_texts: List[str] = None,
                     doc_ids: List[str] = None) -> List[str]:
        """
        确定目标文档列表。

        A榜: doc_ids 直接使用
        B榜: 从题目+选项提取实体 → 匹配实体索引 → 命中目标文档
              匹配不到 → 返回该领域全部文档
        """
        # A榜：题目给出了 doc_ids
        if doc_ids:
            return [d for d in doc_ids if d in self._path_map]

        # B榜：实体匹配
        all_text = question
        if option_texts:
            all_text += ' ' + ' '.join(option_texts)

        entities = self._extract_search_entities(all_text)
        matched_docs = set()

        for entity in entities:
            if entity in self._entity_index:
                for doc_id in self._entity_index[entity]:
                    if self._domain_map.get(doc_id) == domain:
                        matched_docs.add(doc_id)

        if matched_docs:
            return list(matched_docs)

        # 兜底：该领域全部文档
        return [doc_id for doc_id, dom in self._domain_map.items()
                if dom == domain]

    def all_docs_in_domain(self, domain: str) -> List[str]:
        """获取某领域全部文档ID"""
        return [doc_id for doc_id, dom in self._domain_map.items()
                if dom == domain]

    # ================================================================
    # 内部方法
    # ================================================================
    def _read_first_page(self, file_path: str) -> str:
        """读文档第一页文本"""
        try:
            if file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read(3000)  # 前3000字符作为第一页估算
            else:
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    if pdf.pages:
                        return pdf.pages[0].extract_text() or ''
        except Exception:
            pass
        return ''

    def _extract_metadata(self, text: str, domain: str) -> Tuple[str, List[str]]:
        """从第一页提取标题 + 关键实体"""
        title = ''
        entities = []

        if domain == 'financial_contracts':
            # 标题：募集说明书
            m = re.search(r'([^\n]{10,80}(?:募集说明书|发行文件))', text)
            if m:
                title = m.group(1).strip()
            # 实体：发行人
            m = re.search(r'发行人[：:\s]+([^\n]{4,60})', text)
            if m:
                entities.append(m.group(1).strip())
            # 实体：主承销商
            for m in re.finditer(
                r'([一-龥]{2,20}(?:证券|银行|信托|基金)[一-龥]{0,20}(?:有限公司|股份有限公司|公司))',
                text
            ):
                entities.append(m.group(1).strip())

        elif domain == 'financial_reports':
            m = re.search(
                r'([一-龥]{2,12}(?:集团|股份|科技|公司|银行|汽车|能源))'
                r'(?:股份有限公司|有限责任公司|有限公司)?\s*(?:年度报告|年报|20\d{2})',
                text
            )
            if m:
                title = m.group().strip()
                entities.append(m.group(1).strip())

        elif domain == 'insurance':
            m = re.search(r'《([^》]{8,80})》', text)
            if m:
                title = m.group(1).strip()
            m = re.search(
                r'([一-龥]{2,16}(?:财产|人寿|平安|太保|众安|国寿|泰康|新华|人保)[一-龥]{0,16})'
                r'(?:保险|股份有限公司|分公司)',
                text
            )
            if m:
                entities.append(m.group(1).strip())

        elif domain == 'regulatory':
            m = re.search(r'《([^》]{8,80})》', text)
            if m:
                title = m.group(1).strip()
            for body in ['中国人民银行', '国家金融监督管理总局',
                         '中国证券监督管理委员会', '银保监会', '证监会', '国务院']:
                if body in text:
                    entities.append(body)

        elif domain == 'research':
            m = re.search(r'([^\n]{10,80}(?:报告|研究|分析|展望|预测|策略))', text)
            if m:
                title = m.group(1).strip()
            m = re.search(
                r'([一-龥]{2,12}(?:证券|基金|银行|研究|资本|投行))', text
            )
            if m:
                entities.append(m.group(1).strip())

        # 通用实体提取
        for m in re.finditer(
            r'([一-龥]{2,12}(?:集团|股份|有限|公司|科技|汽车|银行))', text
        ):
            e = m.group(1).strip()
            if e not in entities and len(e) >= 3:
                entities.append(e)

        return title, entities[:10]

    @staticmethod
    def _extract_search_entities(text: str) -> List[str]:
        """从题目/选项文本中提取搜索用的实体名"""
        entities = []
        # 公司名
        for m in re.finditer(
            r'([一-龥]{2,20}(?:集团|股份|有限|公司|科技|汽车|银行|证券|保险|基金))',
            text
        ):
            e = m.group(1).strip()
            if e not in entities and len(e) >= 4:
                entities.append(e)
        # 法规引用
        for m in re.finditer(r'《([^》]{4,60})》', text):
            entities.append(m.group(1).strip())
        # 产品名（保险）
        for m in re.finditer(r'([一-龥]{2,16}(?:保险|寿险|财险|产险))', text):
            entities.append(m.group(1).strip())
        return entities

    @property
    def is_built(self) -> bool:
        return self._built

    @property
    def stats(self) -> Dict:
        return {
            'total_docs': len(self._path_map),
            'by_domain': {
                d: sum(1 for dd in self._domain_map.values() if dd == d)
                for d in set(self._domain_map.values())
            },
            'entities_indexed': len(self._entity_index),
        }


# ================================================================
# 单例
# ================================================================
_doc_index_instance: Optional[DocIndex] = None


def get_doc_index() -> DocIndex:
    global _doc_index_instance
    if _doc_index_instance is None:
        _doc_index_instance = DocIndex()
        _doc_index_instance.build()
    return _doc_index_instance


# ================================================================
# 测试
# ================================================================
if __name__ == '__main__':
    index = DocIndex()
    index.build()
    s = index.stats
    print(f"\n总文档: {s['total_docs']}")
    print(f"领域分布: {s['by_domain']}")
    print(f"实体索引: {s['entities_indexed']}")

    # 测试 B 榜解析
    docs = index.resolve_docs(
        'financial_contracts',
        question='关于广东省广晟控股集团有限公司的主体信用评级',
    )
    print(f"\nB榜测试: 匹配到 {len(docs)} 个文档: {docs}")
