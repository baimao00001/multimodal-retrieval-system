"""
文本质量控制体系

功能：
1. 定义文本质量评估指标
2. 执行质量检测
3. 生成质量报告
"""

import os
import json
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple


class TextQualityController:
    QUALITY_METRICS = {
        "完整性指标": {
            "min_characters": 100000,
            "min_chapters": 10,
            "weight": 0.3
        },
        "可读性指标": {
            "max_encoding_issues": 100,
            "min_chinese_ratio": 0.5,
            "weight": 0.3
        },
        "格式规范指标": {
            "max_empty_lines_ratio": 0.3,
            "min_avg_line_length": 10,
            "weight": 0.2
        },
        "内容质量指标": {
            "min_unique_chars": 1000,
            "max_repetition_ratio": 0.1,
            "weight": 0.2
        }
    }
    
    def __init__(self, data_dir: str = None):
        if data_dir is None:
            self.data_dir = Path(__file__).parent.parent / "data" / "novels"
        else:
            self.data_dir = Path(data_dir)
        
        self.report_dir = self.data_dir.parent / "quality_reports"
        self.report_dir.mkdir(parents=True, exist_ok=True)
    
    def analyze_file(self, filepath: Path) -> Dict:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return {"error": str(e), "passed": False}
        
        char_count = len(content)
        line_count = content.count('\n') + 1
        
        chinese_chars = sum(1 for c in content if '\u4e00' <= c <= '\u9fff')
        chinese_ratio = chinese_chars / char_count if char_count > 0 else 0
        
        encoding_issues = content.count('\ufffd')
        
        empty_lines = len(re.findall(r'\n\s*\n', content))
        empty_lines_ratio = empty_lines / line_count if line_count > 0 else 0
        
        lines = content.split('\n')
        non_empty_lines = [l for l in lines if l.strip()]
        avg_line_length = sum(len(l) for l in non_empty_lines) / len(non_empty_lines) if non_empty_lines else 0
        
        unique_chars = len(set(content))
        
        words = re.findall(r'[\u4e00-\u9fff]+', content)
        total_words = len(words)
        unique_words = len(set(''.join(words)))
        repetition_ratio = 1 - (unique_words / total_words) if total_words > 0 else 0
        
        chapter_patterns = [
            r'第[一二三四五六七八九十百千万零]+回',
            r'第\d+回',
            r'Chapter\s+\d+',
        ]
        chapters_found = 0
        for pattern in chapter_patterns:
            chapters_found = max(chapters_found, len(re.findall(pattern, content)))
        
        scores = {}
        
        completeness_score = 0
        if char_count >= self.QUALITY_METRICS["完整性指标"]["min_characters"]:
            completeness_score = 100
        else:
            ratio = char_count / self.QUALITY_METRICS["完整性指标"]["min_characters"]
            completeness_score = ratio * 100
        scores["完整性"] = min(100, completeness_score)
        
        readability_score = 100
        if encoding_issues > self.QUALITY_METRICS["可读性指标"]["max_encoding_issues"]:
            readability_score -= 30
        if chinese_ratio < self.QUALITY_METRICS["可读性指标"]["min_chinese_ratio"]:
            readability_score -= 30
        scores["可读性"] = max(0, readability_score)
        
        format_score = 100
        if empty_lines_ratio > self.QUALITY_METRICS["格式规范指标"]["max_empty_lines_ratio"]:
            format_score -= 20
        if avg_line_length < self.QUALITY_METRICS["格式规范指标"]["min_avg_line_length"]:
            format_score -= 20
        scores["格式规范"] = max(0, format_score)
        
        content_score = 100
        if unique_chars < self.QUALITY_METRICS["内容质量指标"]["min_unique_chars"]:
            content_score -= 30
        if repetition_ratio > self.QUALITY_METRICS["内容质量指标"]["max_repetition_ratio"]:
            content_score -= 20
        scores["内容质量"] = max(0, content_score)
        
        total_score = sum(
            scores[metric] * self.QUALITY_METRICS[list(self.QUALITY_METRICS.keys())[i]]["weight"]
            for i, metric in enumerate(scores.keys())
        )
        
        passed = total_score >= 70
        
        return {
            "filename": filepath.name,
            "char_count": char_count,
            "chinese_chars": chinese_chars,
            "chinese_ratio": round(chinese_ratio, 3),
            "encoding_issues": encoding_issues,
            "line_count": line_count,
            "empty_lines_ratio": round(empty_lines_ratio, 3),
            "avg_line_length": round(avg_line_length, 1),
            "unique_chars": unique_chars,
            "repetition_ratio": round(repetition_ratio, 3),
            "chapters_found": chapters_found,
            "scores": scores,
            "total_score": round(total_score, 1),
            "passed": passed
        }
    
    def analyze_all(self) -> List[Dict]:
        results = []
        
        for txt_file in self.data_dir.glob("*.txt"):
            result = self.analyze_file(txt_file)
            results.append(result)
        
        return results
    
    def generate_report(self, results: List[Dict] = None) -> str:
        if results is None:
            results = self.analyze_all()
        
        report = []
        report.append("=" * 70)
        report.append("文本质量控制报告")
        report.append("=" * 70)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"检测文件数: {len(results)}")
        report.append("")
        
        report.append("一、质量评估标准")
        report.append("-" * 50)
        for metric, values in self.QUALITY_METRICS.items():
            report.append(f"  {metric} (权重: {values['weight']})")
            for key, val in values.items():
                if key != 'weight':
                    report.append(f"    - {key}: {val}")
        report.append("")
        
        report.append("二、文件检测结果")
        report.append("-" * 50)
        
        passed_count = 0
        for result in results:
            if "error" in result:
                report.append(f"  ✗ {result.get('filename', '未知')}: 错误 - {result['error']}")
                continue
            
            status = "✓ 通过" if result["passed"] else "✗ 不通过"
            report.append(f"  {status} {result['filename']}")
            report.append(f"      字符数: {result['char_count']:,}")
            report.append(f"      中文字符比例: {result['chinese_ratio']:.1%}")
            report.append(f"      总分: {result['total_score']}")
            
            if result["passed"]:
                passed_count += 1
            report.append("")
        
        report.append("三、统计摘要")
        report.append("-" * 50)
        report.append(f"  通过检测: {passed_count}/{len(results)}")
        
        if results:
            total_chars = sum(r.get("char_count", 0) for r in results if "error" not in r)
            avg_score = sum(r.get("total_score", 0) for r in results if "error" not in r) / len(results)
            report.append(f"  总字符数: {total_chars:,}")
            report.append(f"  平均质量分: {avg_score:.1f}")
        
        report.append("")
        report.append("四、建议")
        report.append("-" * 50)
        
        failed_files = [r for r in results if not r.get("passed", False)]
        if failed_files:
            report.append("  需要处理的文件:")
            for f in failed_files:
                report.append(f"    - {f['filename']}: 分数 {f.get('total_score', 0)}")
                if f.get("char_count", 0) < 100000:
                    report.append("      建议: 字符数不足，可能为节选版本")
        else:
            report.append("  所有文件均通过质量检测 ✓")
        
        report_text = "\n".join(report)
        
        report_file = self.report_dir / f"quality_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        json_file = self.report_dir / f"quality_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "results": results,
                "summary": {
                    "total_files": len(results),
                    "passed": passed_count,
                    "failed": len(results) - passed_count
                }
            }, f, ensure_ascii=False, indent=2)
        
        return report_text


def main():
    print("=" * 70)
    print("文本质量控制检测")
    print("=" * 70)
    
    controller = TextQualityController()
    
    print("\n正在分析文件...")
    results = controller.analyze_all()
    
    print("\n生成报告...")
    report = controller.generate_report(results)
    print(report)


if __name__ == "__main__":
    main()
