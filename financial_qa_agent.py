# financial_qa_agent.py
"""
金融长文本智能问答Agent — 三阶段精准裁决引擎

核心流程:
  阶段0: DocIndex 轻量启动（~10秒，只做路径映射+实体索引）
  阶段1: 读题 → 拆解选项断言 → 产出字段清单 + 断言列表
  阶段2: 读文档全文 → 按字段清单定向正则提取 → 产出 {字段: 值}
  阶段3: 字段值 vs 断言 → 逐选项裁决 → 只在不确定时调 LLM

支持: A榜(doc_ids) / B榜(无doc_ids时实体匹配)
"""
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dashscope
from dashscope import Generation
from typing import Dict, Any, List, Optional

from config import config
from logger import log
from exceptions import APIError, AnswerParseError

from doc_index import get_doc_index, DocIndex
from claim_parser import ClaimParser, StructuredDemand
from field_extractor import FieldExtractor
from option_verifier import OptionVerifier, AdjudicationResult


class FinancialQAAgent:
    """金融长文本智能问答Agent — 三阶段精准裁决"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.api_key
        dashscope.api_key = self.api_key

        # Token 追踪
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

        # 阶段0 组件: 文档基础设施
        self.doc_index: Optional[DocIndex] = None
        self._doc_text_cache: Dict[str, str] = {}  # doc_id → 全文文本

        # 阶段1-3 组件
        self.claim_parser = ClaimParser()
        self.field_extractor = FieldExtractor()
        self.option_verifier = OptionVerifier()

        # 统计
        self._llm_calls = 0
        self._local_answers = 0

    # ================================================================
    # 阶段0: 确保文档索引就绪
    # ================================================================
    def _ensure_index(self) -> DocIndex:
        if self.doc_index is None:
            self.doc_index = get_doc_index()
        return self.doc_index

    # ================================================================
    # 主入口
    # ================================================================
    def answer_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        回答单道题目（三阶段主流程）。

        Args:
            question_data: 题目 dict
                {qid, domain, question, options, answer_format, doc_ids?}

        Returns:
            {qid, answer, prompt_tokens, completion_tokens, total_tokens, llm_called}
        """
        qid = question_data.get('qid')
        domain = question_data.get('domain', 'financial_contracts')
        domain_name = config.DOMAIN_NAMES.get(domain, domain)

        # 重置 Token 计数（避免上一题的残留值污染本题）
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

        # ---- 阶段1: 读题 → 拆解断言 ----
        log.info(f"{qid} [{domain_name}] 阶段1: 拆解题目")
        demand = self.claim_parser.parse(question_data)

        # 确定目标文档
        index = self._ensure_index()
        if demand.doc_ids:
            target_docs = [d for d in demand.doc_ids if index.get_path(d)]
        else:
            # B榜：实体匹配
            target_docs = index.resolve_docs(
                domain, demand.question,
                list(demand.options.values())
            )
            log.info(f"  B榜匹配: {len(target_docs)} 个文档 -> {target_docs[:5]}")

        if not target_docs:
            log.warning(f"  无可用文档")
            return self._empty_result(qid)

        log.debug(f"  字段清单: {demand.field_list}")
        log.debug(f"  断言数: {len(demand.claims)}")

        # ---- 阶段2: 定向提取字段值 ----
        log.info(f"  阶段2: 定向提取 {len(target_docs)} 个文档, {len(demand.field_list)} 个字段")
        extracted_fields = self._extract_from_docs(target_docs, domain, demand.field_list)

        # 记录缺失字段
        missing = [f for f, v in extracted_fields.items() if v is None]
        if missing:
            log.debug(f"  缺失字段: {missing}")

        # ---- 阶段3: 逐选项裁决 ----
        log.info(f"  阶段3: 裁决 ({demand.answer_format})")
        adjudication = self.option_verifier.adjudicate(
            demand.claims, extracted_fields,
            demand.answer_format,
            demand.question, demand.options
        )

        answer = adjudication.answer
        llm_called = False

        if adjudication.need_llm:
            log.info(f"  本地无法确定，调LLM兜底")
            answer = self._call_llm_fallback(adjudication.llm_prompt, demand.answer_format)
            llm_called = True
            self._llm_calls += 1
        else:
            self._local_answers += 1
            log.info(f"  本地裁决成功！答案={answer}")

        # 安全网：本地裁决返回空答案 → 强制 LLM 兜底
        if not answer and not llm_called:
            log.warning(f"  空答案安全网触发 → 强制LLM兜底")
            fallback_prompt = self.option_verifier._build_llm_prompt(
                demand.question, demand.options, extracted_fields,
                uncertain_for=list(demand.options.keys()),
                reason="本地裁决未产生答案，需要LLM判断",
                answer_format=demand.answer_format
            )
            answer = self._call_llm_fallback(fallback_prompt, demand.answer_format)
            llm_called = True
            self._llm_calls += 1

        # 格式校验
        answer = self._validate_answer(answer, demand.answer_format)

        return {
            'qid': qid,
            'answer': answer,
            'prompt_tokens': self.last_prompt_tokens,
            'completion_tokens': self.last_completion_tokens,
            'total_tokens': self.last_prompt_tokens + self.last_completion_tokens,
            'llm_called': llm_called,
            'local_confidence': round(adjudication.confidence, 3),
        }

    # ================================================================
    # 阶段2: 按需读取文档 + 定向提取
    # ================================================================
    def _extract_from_docs(self, doc_ids: List[str], domain: str,
                           field_list: List[str]) -> Dict[str, Any]:
        """
        按 doc_ids 加载文档全文 → 按 field_list 提取字段。
        多文档时做字段合并（第一个非空值优先）。
        """
        merged = {f: None for f in field_list}

        for doc_id in doc_ids:
            text = self._get_doc_text(doc_id)
            if not text:
                continue

            fields = self.field_extractor.extract_fields(text, domain, field_list)

            # 合并：只填充仍未取到的字段
            for f in field_list:
                if merged[f] is None and fields.get(f) is not None:
                    merged[f] = fields[f]

            # 法规领域：额外提取条款内容
            if domain == 'regulatory':
                article_nums = [f for f in field_list
                                if f == 'article_content']
                if article_nums:
                    # 从 claims 中获知具体条款号（在阶段3中按需调用 extract_article）
                    pass

            # 如果所有字段都已取到 → 提前结束
            if all(merged[f] is not None for f in field_list):
                break

        return merged

    def _get_doc_text(self, doc_id: str) -> str:
        """获取文档全文（带缓存）"""
        if doc_id in self._doc_text_cache:
            return self._doc_text_cache[doc_id]

        path = self._ensure_index().get_path(doc_id)
        if not path:
            log.warning(f"  文档未找到: {doc_id}")
            return ''

        text = self._read_file(path)
        if text:
            self._doc_text_cache[doc_id] = text
            log.debug(f"  文档读取: {doc_id} ({len(text)} 字符)")
        return text

    def _read_file(self, file_path: str, max_pages: int = None) -> str:
        """读取 PDF/TXT 全文"""
        if max_pages is None:
            max_pages = config.MAX_PDF_PAGES  # 0 = 不限

        try:
            if file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()

            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                total_pages = len(pdf.pages)
                pages_to_read = max_pages if max_pages > 0 else total_pages
                pages = pdf.pages[:pages_to_read]
                text = ''.join((p.extract_text() or '') + '\n' for p in pages)
                if max_pages > 0 and total_pages > max_pages:
                    log.warning(f"  PDF截断: {total_pages}页 → 仅读{max_pages}页")
                return text
        except Exception as e:
            log.error(f"  PDF读取错误 [{file_path}]: {e}")
            return ''

    # ================================================================
    # LLM 兜底
    # ================================================================
    def _call_llm_fallback(self, prompt: str, answer_format: str) -> str:
        """LLM 兜底调用（仅传最小上下文）"""
        max_tokens = config.LLM_FALLBACK_MAX_TOKENS
        response = self._call_qwen(prompt, max_tokens=max_tokens)
        answer = self._extract_answer(response, answer_format)
        return answer

    def _call_qwen(self, prompt: str, max_tokens: int = None) -> str:
        """调用 Qwen API"""
        max_tokens = max_tokens or config.LLM_FALLBACK_MAX_TOKENS
        try:
            response = Generation.call(
                model=config.model_name,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=0.8,
                result_format='message'
            )

            if response.status_code != 200:
                log.error(f"  API错误 [{response.status_code}]: {response.message}")
                self.last_prompt_tokens = 0
                self.last_completion_tokens = 0
                return ""

            if hasattr(response, 'usage') and response.usage:
                self.last_prompt_tokens = getattr(response.usage, 'input_tokens', 0)
                self.last_completion_tokens = getattr(response.usage, 'output_tokens', 0)

            if (hasattr(response, 'output') and response.output
                    and hasattr(response.output, 'choices')
                    and response.output.choices):
                return response.output.choices[0].message.content

            return ""
        except Exception as e:
            log.error(f"  API调用异常: {e}")
            return ""

    # ================================================================
    # 答案提取（保留原有多策略逻辑）
    # ================================================================
    def _extract_answer(self, response: str, answer_format: str) -> str:
        """从LLM响应中提取答案 — 多策略递进"""
        if not response or not response.strip():
            return ''

        # S1: 显式答案声明
        patterns = [
            r'正确答案[：:\s是为]+\s*([A-D]+)',
            r'正确选项[：:\s是为]+\s*([A-D]+)',
            r'最终答案[：:\s是为]+\s*([A-D]+)',
            r'(?:^|\n)\s*答案[：:\s是为]+\s*([A-D]+)',
            r'\*\*答案[：:\s]*\*\*\s*([A-D]+)',
            r'(?i)\banswer\s*(?:is\s*)?[：:\s]+\s*([A-D]+)',
            r'[因此综上]+[，,]?\s*答案[：:\s是为]+\s*([A-D]+)',
            r'[因此综上]+[，,]?\s*[应选该]*选择\s*([A-D]+)',
            r'(?:^|\n)\s*([A-D]{1,4})\s*$',
        ]
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.MULTILINE)
            if match:
                answer = ''.join(c for c in match.group(1).upper() if c in 'ABCD')
                if answer:
                    if answer_format in ('mcq', 'tf'):
                        return answer[0]
                    return ''.join(sorted(set(answer)))

        # S2: 多选逐项裁决格式
        if answer_format == 'multi':
            correct = []
            for opt in ['A', 'B', 'C', 'D']:
                if re.search(rf'选项\s*{opt}\s*[:：]\s*\[?正确\]?', response):
                    correct.append(opt)
            if len(correct) >= 2:
                return ''.join(sorted(set(correct)))

        # S3: 末尾字母提取
        tail = response[-300:]
        letters = re.findall(r'[A-D]', tail.upper())
        if letters:
            if answer_format in ('mcq', 'tf'):
                return letters[-1]
            return ''.join(sorted(set(letters)))

        # S4: Fallback
        log.warning(f"  答案提取失败: response[:200]={response[:200]}")
        return ''

    def _validate_answer(self, answer: str, answer_format: str) -> str:
        """验证答案格式 —— 绝不返回空字符串"""
        if answer_format == 'multi':
            valid = sorted(set(c for c in answer.upper() if c in 'ABCD'))
            return ''.join(valid) if valid else 'A'  # 终极兜底：至少选A
        else:
            if not answer:
                return 'A'
            first = answer[0].upper()
            return first if first in 'ABCD' else 'A'

    def _empty_result(self, qid: str) -> Dict:
        return {
            'qid': qid, 'answer': '',
            'prompt_tokens': 0, 'completion_tokens': 0,
            'total_tokens': 0, 'llm_called': False,
            'local_confidence': 0.0,
        }

    # ================================================================
    # 统计
    # ================================================================
    @property
    def stats(self) -> Dict:
        return {
            'doc_cache_size': len(self._doc_text_cache),
            'llm_calls': self._llm_calls,
            'local_answers': self._local_answers,
        }


# ================================================================
# 测试
# ================================================================
def test_agent():
    """测试 Agent 三阶段流程"""
    import json

    # 查找题目
    question_path = config.get_question_path("group_a", "financial_contracts")
    if not os.path.exists(question_path):
        print(f"题目文件不存在: {question_path}")
        return

    with open(question_path, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"共加载 {len(questions)} 道题目\n")

    agent = FinancialQAAgent()

    # 测试第一题
    first_question = questions[0]
    print(f"题目: {first_question['question']}")
    print(f"选项:")
    for k, v in first_question.get('options', {}).items():
        print(f"  {k}. {v}")
    print(f"题型: {first_question.get('answer_format', 'mcq')}")
    print(f"文档IDs: {first_question.get('doc_ids', [])}")
    print("-" * 50)

    result = agent.answer_question(first_question)
    print(f"\n答案: {result['answer']}")
    print(f"LLM调用: {result['llm_called']}")
    print(f"本地置信度: {result.get('local_confidence', 'N/A')}")
    print(f"Token: {result['total_tokens']} "
          f"(输入: {result['prompt_tokens']}, 输出: {result['completion_tokens']})")


if __name__ == '__main__':
    test_agent()
