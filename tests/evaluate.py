"""
RAG 评估脚本 — 关键词匹配法
用法: python tests/evaluate.py
依赖: pip install openpyxl
"""

import openpyxl
import json
import os

def evaluate_answer(question, answer, expected_keywords):
    """
    简单关键词匹配评估。
    输入:
        question: 问题文本 (str)
        answer: RAG 链路返回的回答 (str)
        expected_keywords: 期望出现的关键词列表 (list)
    返回:
        dict: {score, found_keywords, missed_keywords, total, passed}
    """
    answer_lower = answer.lower()
    found = []
    missed = []
    for kw in expected_keywords:
        if kw.lower().strip() in answer_lower:
            found.append(kw.strip())
        else:
            missed.append(kw.strip())
    
    score = len(found) / len(expected_keywords) if expected_keywords else 0
    return {
        "score": round(score, 3),
        "found_keywords": found,
        "missed_keywords": missed,
        "total": len(expected_keywords),
        "found_count": len(found),
    }


def evaluate_from_excel(excel_path="tests/test_cases.xlsx", sheet_name="测试用例"):
    """
    从 Excel 读取测试用例，逐条评估。
    Excel 格式:
        列A: 编号
        列B: 类别
        列C: 难度
        列D: 问题
        列E: 期望关键词（逗号分隔）
        列F: 关键词数量
        列G: 最低通过分
        列H: 评估说明
        列I: RAG回答（需要你先填入）
    """
    wb = openpyxl.load_workbook(excel_path)
    ws = wb[sheet_name]
    
    results = []
    total_score = 0
    passed_count = 0
    
    print("=" * 60)
    print("RAG 知识库评估基线 — 评估结果")
    print("=" * 60)
    
    for row in range(5, 25):  # 20条测试用例在行5-24
        case_id = ws.cell(row=row, column=1).value
        if not case_id:
            continue
        
        category = ws.cell(row=row, column=2).value
        difficulty = ws.cell(row=row, column=3).value
        question = ws.cell(row=row, column=4).value
        keywords_str = ws.cell(row=row, column=5).value
        min_pass = ws.cell(row=row, column=7).value or 0.5
        
        # 解析关键词
        if keywords_str:
            keywords = [k.strip() for k in keywords_str.split(',')]
        else:
            keywords = []
        
        # 尝试从第9列读取回答（如果已填入）
        answer = ws.cell(row=row, column=9).value
        if not answer:
            print(f"\n{case_id} [{category}] {difficulty}")
            print(f"  问题: {question}")
            print(f"  [跳过] 第9列无回答数据，请先运行RAG链路获取回答")
            continue
        
        # 评估
        result = evaluate_answer(question, answer, keywords)
        total_score += result["score"]
        passed = result["score"] >= min_pass
        if passed:
            passed_count += 1
        
        print(f"\n{case_id} [{category}] {difficulty}")
        print(f"  问题: {question}")
        print(f"  得分: {result['score']:.2f} (最低通过: {min_pass}) {'PASS' if passed else 'FAIL'}")
        print(f"  命中关键词 ({result['found_count']}/{result['total']}): {', '.join(result['found_keywords'])}")
        if result['missed_keywords']:
            print(f"  遗漏关键词: {', '.join(result['missed_keywords'])}")
        
        results.append({
            "case_id": case_id,
            "category": category,
            "difficulty": difficulty,
            "question": question,
            "score": result["score"],
            "passed": passed,
            "found": result["found_keywords"],
            "missed": result["missed_keywords"],
            "min_pass": min_pass,
        })
    
    # 汇总
    evaluated = len(results)
    avg_score = total_score / evaluated if evaluated > 0 else 0
    print("\n" + "=" * 60)
    print(f"评估完成: {evaluated} 条")
    print(f"平均分: {avg_score:.2f}")
    print(f"通过率: {passed_count}/{evaluated} ({passed_count/evaluated*100:.0f}%)" if evaluated > 0 else "无数据")
    print(f"目标: 平均分 >= 0.80")
    print("=" * 60)
    
    # 按难度分组统计
    for diff in ['简单', '中等', '困难']:
        diff_results = [r for r in results if r['difficulty'] == diff]
        if diff_results:
            diff_avg = sum(r['score'] for r in diff_results) / len(diff_results)
            diff_pass = sum(1 for r in diff_results if r['passed'])
            print(f"  {diff}: 平均 {diff_avg:.2f}, 通过 {diff_pass}/{len(diff_results)}")
    
    # 按类别分组统计
    for cat in ['知识问答', '简单分析']:
        cat_results = [r for r in results if r['category'] == cat]
        if cat_results:
            cat_avg = sum(r['score'] for r in cat_results) / len(cat_results)
            cat_pass = sum(1 for r in cat_results if r['passed'])
            print(f"  {cat}: 平均 {cat_avg:.2f}, 通过 {cat_pass}/{len(cat_results)}")
    
    return results


def evaluate_from_dicts(test_cases):
    """
    直接从字典列表评估，不需要 Excel。
    test_cases: [{"id": "TC01", "question": "...", "answer": "...", "keywords": ["...", "..."]}, ...]
    """
    results = []
    total_score = 0
    
    for tc in test_cases:
        result = evaluate_answer(tc["question"], tc["answer"], tc["keywords"])
        total_score += result["score"]
        results.append({**tc, **result})
    
    avg = total_score / len(test_cases) if test_cases else 0
    return {"results": results, "average_score": avg}


if __name__ == "__main__":
    import sys
    
    # 默认从 Excel 读取
    excel_path = "tests/test_cases_300_0_5_0.1_plus.xlsx"
    if len(sys.argv) > 1:
        excel_path = sys.argv[1]
    
    if os.path.exists(excel_path):
        evaluate_from_excel(excel_path)
    else:
        print(f"错误: 找不到文件 {excel_path}")
        print("请确保测试用例 Excel 文件存在，或运行: python tests/evaluate.py <路径>")
        print("\n也可以直接使用 evaluate_from_dicts() 函数进行评估:")
        print("  from tests.evaluate import evaluate_from_dicts")
        print("  results = evaluate_from_dicts([")
        print("      {'id': 'TC01', 'question': '...', 'answer': '...', 'keywords': ['...']},")
        print("  ])")