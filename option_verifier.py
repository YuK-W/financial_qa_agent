# option_verifier.py
"""
逐选项裁决引擎 — 阶段3 的核心模块

字段值 vs 选项断言 → 逐断言比对 → 逐选项裁决 → 按题型汇总
只在不确定时调度 LLM（且只传最小上下文）。

用法:
    verifier = OptionVerifier()
    answer, need_llm, llm_ctx = verifier.adjudicate(
        claims, extracted_fields, answer_format
    )
"""
import re
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from claim_parser import Claim


# ================================================================
# 数据结构
# ================================================================
@dataclass
class ClaimResult:
    """单个断言的比对结果"""
    claim: Claim
    fact_value: Any          # 从文档提取的实际值
    match: bool              # 是否匹配
    confidence: float        # 置信度 0~1
    reason: str              # 说明


@dataclass
class OptionVerdict:
    """单个选项的裁决结果"""
    opt: str
    verdict: str             # 'correct' | 'wrong' | 'uncertain'
    total_claims: int
    matched_claims: int
    claim_results: List[ClaimResult] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class AdjudicationResult:
    """裁决汇总"""
    answer: str                          # 最终答案（不确定时可能为空）
    verdicts: Dict[str, OptionVerdict]   # opt → verdict
    need_llm: bool
    llm_prompt: str                      # LLM 兜底的最小上下文
    confidence: float                    # 整体置信度 0~1


# ================================================================
# OptionVerifier
# ================================================================
class OptionVerifier:
    """逐选项裁决引擎"""

    def __init__(self, numerical_calculator=None):
        self.calculator = numerical_calculator

    # ================================================================
    # 主入口
    # ================================================================
    def adjudicate(self, claims: List[Claim],
                   extracted_fields: Dict[str, Any],
                   answer_format: str,
                   question: str = '',
                   options: Dict[str, str] = None) -> AdjudicationResult:
        """
        逐选项裁决 → 按题型汇总。

        Args:
            claims: 阶段1产出的断言列表
            extracted_fields: 阶段2产出的字段值
                {field_key: value}，value 可能是 str / dict(raw,value,unit) / None
            answer_format: 'mcq' / 'tf' / 'multi'
            question: 原始问题文本（LLM兜底时用）
            options: 原始选项文本（LLM兜底时用）

        Returns:
            AdjudicationResult
        """
        options = options or {}

        # ---- 步骤1: 逐断言比对 ----
        claim_results = []
        for claim in claims:
            fact = extracted_fields.get(claim.field)
            cr = self._compare_claim(claim, fact)
            claim_results.append(cr)

        # ---- 步骤2: 逐选项汇总 ----
        verdicts = {}
        all_opts = sorted(set(c.opt for c in claims))
        for opt in all_opts:
            opt_results = [cr for cr in claim_results if cr.claim.opt == opt]
            verdicts[opt] = self._judge_option(opt, opt_results)

        # ---- 步骤3: 按题型最终裁决 ----
        if answer_format == 'multi':
            answer, need_llm, llm_prompt = self._adjudicate_multi(
                verdicts, extracted_fields, question, options
            )
        else:  # mcq / tf
            answer, need_llm, llm_prompt = self._adjudicate_single(
                verdicts, extracted_fields, question, options, answer_format
            )

        confidence = self._overall_confidence(verdicts)

        return AdjudicationResult(
            answer=answer,
            verdicts=verdicts,
            need_llm=need_llm,
            llm_prompt=llm_prompt,
            confidence=confidence,
        )

    # ================================================================
    # 单断言比对
    # ================================================================
    def _compare_claim(self, claim: Claim, fact: Any) -> ClaimResult:
        """比较一个断言和文档实际值"""
        if fact is None:
            return ClaimResult(
                claim, None, False, 0.0,
                f"字段 '{claim.field_label}' 在文档中未提取到"
            )

        # 提取可比对的值
        fact_str = self._to_comparable_str(fact)
        fact_num = self._to_numeric(fact)
        expect_num = claim.expect_value

        # 数值比较
        if fact_num is not None and expect_num is not None:
            return self._compare_numeric(claim, fact_num, fact_str, expect_num)

        # 字符串比较
        return self._compare_string(claim, fact_str)

    def _compare_numeric(self, claim: Claim, fact_num: float,
                         fact_str: str, expect_num: float) -> ClaimResult:
        """数值断言比对"""
        op = claim.operator

        if op == 'eq':
            # 容差比较：1% 偏差内视为匹配
            tolerance = max(abs(fact_num), abs(expect_num), 1) * 0.01
            match = abs(fact_num - expect_num) <= tolerance
            conf = 0.95 if match else 0.05
            reason = (f"文档值={fact_str}({fact_num:.0f}), "
                      f"选项期望={claim.expect_raw}({expect_num:.0f}), "
                      f"{'匹配' if match else '不匹配'}")
        elif op == 'lte':
            match = fact_num <= expect_num
            conf = 0.90 if match else 0.10
            reason = (f"文档值={fact_str}({fact_num:.0f}), "
                      f"选项期望≤{expect_num:.0f}, "
                      f"{'满足' if match else '不满足'}")
        elif op == 'gte':
            match = fact_num >= expect_num
            conf = 0.90 if match else 0.10
            reason = (f"文档值={fact_str}({fact_num:.0f}), "
                      f"选项期望≥{expect_num:.0f}, "
                      f"{'满足' if match else '不满足'}")
        elif op == 'ne':
            tolerance = max(abs(fact_num), abs(expect_num), 1) * 0.01
            match = abs(fact_num - expect_num) > tolerance
            conf = 0.95 if match else 0.05
            reason = f"文档值={fact_str}, 选项期望≠{expect_num:.0f}, {'匹配' if match else '不匹配'}"
        else:
            match, conf, reason = False, 0.5, f"未知比较运算符: {op}"

        return ClaimResult(claim, fact_str, match, conf, reason)

    def _compare_string(self, claim: Claim, fact_str: str) -> ClaimResult:
        """字符串断言比对"""
        op = claim.operator
        expect = claim.expect_raw

        if op == 'eq':
            # 精确相等（忽略空格）
            match = fact_str.strip() == expect.strip()
            conf = 0.95 if match else 0.05
        elif op == 'contains':
            # 包含匹配：文档值包含期望值 或 期望值包含文档值
            match = expect in fact_str or fact_str in expect
            conf = 0.85 if match else 0.15
        elif op == 'not_contains':
            match = expect not in fact_str
            conf = 0.85 if match else 0.15
        else:
            match = expect in fact_str or fact_str in expect
            conf = 0.80 if match else 0.20

        reason = (f"文档值='{fact_str[:80]}', "
                  f"选项期望'{op}'='{expect[:80]}', "
                  f"{'匹配' if match else '不匹配'}")

        return ClaimResult(claim, fact_str, match, conf, reason)

    # ================================================================
    # 逐选项裁决
    # ================================================================
    def _judge_option(self, opt: str, results: List[ClaimResult]) -> OptionVerdict:
        """对一个选项的所有断言结果进行裁决"""
        total = len(results)
        if total == 0:
            return OptionVerdict(opt, 'uncertain', 0, 0, [], 0.5)

        matched = sum(1 for r in results if r.match)
        definitively_wrong = sum(1 for r in results if r.confidence < 0.1)

        # 置信度 = 断言置信度的加权平均
        avg_confidence = (sum(r.confidence for r in results) / total) if total > 0 else 0.5

        # 裁决规则:
        # 1. 有关键断言被明确证伪 (conf<0.1) → wrong
        if definitively_wrong > 0:
            verdict = 'wrong'
        # 2. 全部断言匹配且高置信 → correct
        elif matched == total and avg_confidence >= 0.7:
            verdict = 'correct'
        # 3. 全部不匹配 → wrong
        elif matched == 0:
            verdict = 'wrong'
        # 4. 高置信但部分不匹配 → 按比例判断
        elif avg_confidence >= 0.8:
            verdict = 'correct' if matched >= total * 0.75 else 'wrong'
        # 5. 中等置信 → 不确定
        else:
            verdict = 'uncertain'

        return OptionVerdict(
            opt=opt,
            verdict=verdict,
            total_claims=total,
            matched_claims=matched,
            claim_results=results,
            confidence=avg_confidence,
        )

    # ================================================================
    # 题型裁决
    # ================================================================
    def _adjudicate_single(self, verdicts: Dict[str, OptionVerdict],
                           extracted_fields: Dict, question: str,
                           options: Dict, answer_format: str
                           ) -> Tuple[str, bool, str]:
        """
        单选/判断 裁决：
          - 恰好1个 correct → 直接输出
          - 0个或多个 correct → 不确定 → 调LLM
        """
        correct_opts = [opt for opt, v in verdicts.items() if v.verdict == 'correct']
        uncertain_opts = [opt for opt, v in verdicts.items() if v.verdict == 'uncertain']

        is_tf = (answer_format == 'tf')

        # 情况1: 恰好1个正确
        if len(correct_opts) == 1 and not uncertain_opts:
            return correct_opts[0], False, ''

        # 情况2: 全部 wrong（可能评判过严 → LLM兜底）
        if len(correct_opts) == 0 and not uncertain_opts:
            prompt = self._build_llm_prompt(
                question, options, extracted_fields,
                uncertain_for=list(verdicts.keys()),
                reason="所有选项均未通过本地裁决",
                answer_format=answer_format
            )
            return '', True, prompt

        # 情况3: 多个 correct 或 有 uncertain
        candidates = correct_opts + uncertain_opts
        prompt = self._build_llm_prompt(
            question, options, extracted_fields,
            uncertain_for=candidates,
            reason=f"候选选项={candidates}",
            answer_format=answer_format
        )
        return '', True, prompt

    def _adjudicate_multi(self, verdicts: Dict[str, OptionVerdict],
                          extracted_fields: Dict, question: str,
                          options: Dict
                          ) -> Tuple[str, bool, str]:
        """
        多选题裁决：每个选项独立判断
          - correct → 加入答案
          - wrong → 排除
          - uncertain → 调LLM（只对该选项）
          - 全wrong/全不确定 → 调LLM（全部选项）
        """
        answer_chars = []
        uncertain_for = []

        for opt, v in sorted(verdicts.items()):
            if v.verdict == 'correct':
                answer_chars.append(opt)
            elif v.verdict == 'uncertain':
                uncertain_for.append(opt)

        # 全部 wrong 或 全部 uncertain → LLM 兜底
        if not answer_chars and not uncertain_for:
            prompt = self._build_llm_prompt(
                question, options, extracted_fields,
                uncertain_for=list(options.keys()),
                reason="所有选项均未通过本地裁决",
                multi_hint=True,
            )
            return '', True, prompt

        if uncertain_for:
            prompt = self._build_llm_prompt(
                question, options, extracted_fields,
                uncertain_for=uncertain_for,
                reason=f"已确定正确={answer_chars}, 不确定={uncertain_for}",
                multi_hint=True,
            )
            return ''.join(answer_chars), True, prompt

        # 全部确定 → 直接输出
        return ''.join(sorted(answer_chars)), False, ''

    # ================================================================
    # LLM 最小兜底 Prompt
    # ================================================================
    def _build_llm_prompt(self, question: str, options: Dict,
                          extracted_fields: Dict,
                          uncertain_for: List[str],
                          reason: str,
                          multi_hint: bool = False,
                          answer_format: str = 'mcq') -> str:
        """
        构建 LLM 兜底 Prompt —— 只传最小上下文：
          - 问题 / 陈述（判断题）
          - 不确定的选项（不是全部4个）
          - 已提取的字段值（紧凑表格）
        """
        # 格式化已提取字段
        facts_lines = []
        for field_key, value in extracted_fields.items():
            if value is None:
                facts_lines.append(f"- {field_key}: **未提取到**")
            elif isinstance(value, dict):
                facts_lines.append(f"- {field_key}: {value.get('raw', value)}")
            else:
                facts_lines.append(f"- {field_key}: {value}")
        facts_text = '\n'.join(facts_lines) if facts_lines else "（无已提取事实）"

        # 格式化不确定的选项
        opts_lines = []
        for opt in uncertain_for:
            if opt in options:
                opts_lines.append(f"{opt}. {options[opt]}")
        opts_text = '\n'.join(opts_lines)

        # 按题型给出不同的指令
        if answer_format == 'tf':
            type_hint = (
                "【判断题】你需要判断问题中的陈述是否正确。\n"
                "A = 陈述正确（与文档事实一致）\n"
                "B = 陈述错误（与文档事实矛盾或文档无相关证据）\n"
                "重要：你只能输出 A 或 B，禁止输出'无法判断'。"
                "如果文档事实不足以确认，请根据已有事实做最合理的推断。"
            )
        elif multi_hint:
            type_hint = "【多选题】每个选项独立判断正确/错误。只输出所有正确的选项字母（如 ABC）。"
        else:
            type_hint = (
                "【单选题】从以下候选选项中选择最正确的一个。\n"
                "如果无法完全确定，选择与文档事实最一致的那个。"
            )

        prompt = (
            f"你是一个金融分析专家。请根据文档中提取的事实，判断题目答案。\n\n"
            f"## 问题\n{question}\n\n"
            f"## 文档事实（已提取）\n{facts_text}\n\n"
            f"## 需要判断的选项\n{opts_text}\n\n"
            f"## 判断说明\n{reason}\n\n"
            f"## 要求\n{type_hint}\n\n"
            f"请严格输出：正确答案：X"
        )
        return prompt

    # ================================================================
    # 辅助方法
    # ================================================================
    def _overall_confidence(self, verdicts: Dict[str, OptionVerdict]) -> float:
        """整体置信度"""
        if not verdicts:
            return 0.0
        return sum(v.confidence for v in verdicts.values()) / len(verdicts)

    @staticmethod
    def _to_comparable_str(value: Any) -> str:
        """提取可比较的字符串值"""
        if value is None:
            return ''
        if isinstance(value, dict):
            return str(value.get('raw', value.get('value', '')))
        return str(value)

    @staticmethod
    def _to_numeric(value: Any) -> Optional[float]:
        """提取可比较的数值"""
        if value is None:
            return None
        if isinstance(value, dict):
            if 'value' in value:
                return float(value['value'])
        if isinstance(value, (int, float)):
            return float(value)
        # 尝试从字符串解析
        if isinstance(value, str):
            m = re.search(r'(\d+(?:\.\d+)?)', value)
            if m:
                return float(m.group(1))
        return None


# ================================================================
# 测试
# ================================================================
if __name__ == '__main__':
    from claim_parser import ClaimParser
    from field_extractor import FieldExtractor

    # 阶段1
    parser = ClaimParser()
    question_data = {
        'qid': 'fc_001',
        'domain': 'financial_contracts',
        'question': '关于发行人主体信用评级和发行规模，以下说法正确的是？',
        'options': {
            'A': '主体信用评级为AA+，发行规模不超过50亿元',
            'B': '主体信用评级为AAA，发行规模不超过10亿元',
            'C': '主体信用评级为AA+，发行规模不超过10亿元',
            'D': '主体信用评级为AAA，发行规模不超过50亿元',
        },
        'answer_format': 'mcq',
        'doc_ids': ['text01'],
    }
    demand = parser.parse(question_data)

    # 阶段2
    extractor = FieldExtractor()
    contract_text = """
    发行人：广东省广晟控股集团有限公司
    本期债券发行金额：不超过10亿元（含10亿元）
    主体信用评级：AAA
    """
    fields = extractor.extract_fields(
        contract_text, 'financial_contracts', demand.field_list
    )

    # 阶段3
    verifier = OptionVerifier()
    result = verifier.adjudicate(
        demand.claims, fields, demand.answer_format,
        question_data['question'], question_data['options']
    )

    print(f"答案: '{result.answer}'")
    print(f"需要LLM: {result.need_llm}")
    print(f"置信度: {result.confidence:.2f}")
    print(f"\n逐选项裁决:")
    for opt, v in sorted(result.verdicts.items()):
        print(f"  选项{opt}: {v.verdict} (matched={v.matched_claims}/{v.total_claims}, "
              f"conf={v.confidence:.2f})")
        for cr in v.claim_results:
            print(f"    [{cr.claim.field_label}] {cr.reason[:100]}")
