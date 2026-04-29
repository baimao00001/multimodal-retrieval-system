"""
图书文本数据采集管理器

功能：
1. 统一管理多个数据源的爬虫
2. 提供文本质量检测
3. 生成采集报告
"""

import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import urllib.request
import urllib.error

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BookDataCollector:
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data" / "novels"
    LOG_DIR = PROJECT_ROOT / "logs" / "crawler"
    
    QUALITY_STANDARDS = {
        "min_characters": 100000,
        "max_encoding_issues": 100,
        "min_quality_score": 70
    }
    
    GUTENBERG_BOOKS = [
        {"name": "红楼梦", "ebook_id": 24264, "author": "曹雪芹", "expected_chars": 800000},
        {"name": "西游记", "ebook_id": 23962, "author": "吴承恩", "expected_chars": 700000},
        {"name": "子不語", "ebook_id": 25245, "author": "袁枚", "expected_chars": 300000},
        {"name": "聊斋志异", "ebook_id": None, "author": "蒲松龄", "expected_chars": 500000},
        {"name": "平妖傳", "ebook_id": 25248, "author": "罗贯中", "expected_chars": 100000},
    ]
    
    def __init__(self):
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)
        
        self.session_log = {
            "start_time": datetime.now().isoformat(),
            "downloads": [],
            "quality_checks": [],
            "errors": []
        }
    
    def download_from_gutenberg(self, ebook_id: int, save_name: str = None) -> Tuple[bool, str, int]:
        if save_name is None:
            save_name = f"pg{ebook_id}.txt"
        
        filepath = self.DATA_DIR / save_name
        
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                char_count = len(f.read())
            logger.info(f"文件已存在: {save_name} ({char_count:,} 字符)")
            return True, str(filepath), char_count
        
        url = f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}.txt"
        
        logger.info(f"正在下载: {url}")
        
        try:
            req = urllib.request.Request(
                url,
                headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                }
            )
            
            with urllib.request.urlopen(req, timeout=60) as response:
                content = response.read()
                text_content = content.decode('utf-8')
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(text_content)
                
                char_count = len(text_content)
                logger.info(f"下载完成: {save_name} ({char_count:,} 字符)")
                
                self.session_log["downloads"].append({
                    "source": "gutenberg",
                    "ebook_id": ebook_id,
                    "filename": save_name,
                    "char_count": char_count,
                    "timestamp": datetime.now().isoformat()
                })
                
                time.sleep(1.5)
                
                return True, str(filepath), char_count
                
        except Exception as e:
            error_msg = f"下载失败: {str(e)}"
            logger.error(error_msg)
            self.session_log["errors"].append({
                "ebook_id": ebook_id,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            return False, error_msg, 0
    
    def check_text_quality(self, filepath: Path) -> Dict:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return {
                "filepath": str(filepath),
                "passed": False,
                "error": str(e)
            }
        
        char_count = len(content)
        line_count = content.count('\n')
        
        chinese_chars = sum(1 for c in content if '\u4e00' <= c <= '\u9fff')
        chinese_ratio = chinese_chars / char_count if char_count > 0 else 0
        
        encoding_issues = content.count('\ufffd')
        
        quality_score = 100
        
        if char_count < self.QUALITY_STANDARDS["min_characters"]:
            quality_score -= 20
        if encoding_issues > self.QUALITY_STANDARDS["max_encoding_issues"]:
            quality_score -= 30
        if chinese_ratio < 0.5:
            quality_score -= 20
        
        passed = quality_score >= self.QUALITY_STANDARDS["min_quality_score"]
        
        result = {
            "filepath": filepath.name,
            "char_count": char_count,
            "line_count": line_count,
            "chinese_chars": chinese_chars,
            "chinese_ratio": round(chinese_ratio, 3),
            "encoding_issues": encoding_issues,
            "quality_score": quality_score,
            "passed": passed
        }
        
        self.session_log["quality_checks"].append(result)
        
        return result
    
    def batch_download(self) -> Dict:
        results = {
            "success": [],
            "failed": [],
            "skipped": []
        }
        
        logger.info("=" * 60)
        logger.info("开始批量下载图书")
        logger.info("=" * 60)
        
        for i, book in enumerate(self.GUTENBERG_BOOKS, 1):
            logger.info(f"\n[{i}/{len(self.GUTENBERG_BOOKS)}] {book['name']}")
            
            if book["ebook_id"] is None:
                logger.info(f"  跳过: 无eBook ID")
                results["skipped"].append(book["name"])
                continue
            
            save_name = f"{book['name']}_完整版.txt"
            success, message, char_count = self.download_from_gutenberg(
                book["ebook_id"], save_name
            )
            
            if success:
                quality = self.check_text_quality(self.DATA_DIR / save_name)
                
                results["success"].append({
                    "name": book["name"],
                    "ebook_id": book["ebook_id"],
                    "char_count": char_count,
                    "quality_score": quality["quality_score"],
                    "quality_passed": quality["passed"]
                })
            else:
                results["failed"].append({
                    "name": book["name"],
                    "ebook_id": book["ebook_id"],
                    "error": message
                })
        
        return results
    
    def generate_report(self, results: Dict) -> str:
        report = []
        report.append("=" * 60)
        report.append("图书文本数据采集报告")
        report.append("=" * 60)
        report.append(f"采集时间: {self.session_log['start_time']}")
        report.append("")
        
        report.append("一、下载统计")
        report.append("-" * 40)
        report.append(f"成功下载: {len(results['success'])} 本")
        report.append(f"下载失败: {len(results['failed'])} 本")
        report.append(f"跳过: {len(results['skipped'])} 本")
        report.append("")
        
        if results["success"]:
            report.append("二、成功下载的图书")
            report.append("-" * 40)
            total_chars = 0
            for book in results["success"]:
                quality_status = "✓" if book["quality_passed"] else "△"
                report.append(
                    f"  {quality_status} {book['name']}: {book['char_count']:,} 字符 "
                    f"(质量分: {book['quality_score']})"
                )
                total_chars += book["char_count"]
            report.append(f"\n  总字符数: {total_chars:,}")
            report.append("")
        
        if results["failed"]:
            report.append("三、下载失败的图书")
            report.append("-" * 40)
            for book in results["failed"]:
                report.append(f"  ✗ {book['name']}: {book['error']}")
            report.append("")
        
        if results["skipped"]:
            report.append("四、跳过的图书")
            report.append("-" * 40)
            for name in results["skipped"]:
                report.append(f"  - {name}")
            report.append("")
        
        report.append("五、质量评估")
        report.append("-" * 40)
        report.append(f"最低字符要求: {self.QUALITY_STANDARDS['min_characters']:,}")
        report.append(f"最低质量分数: {self.QUALITY_STANDARDS['min_quality_score']}")
        
        passed_count = sum(1 for b in results["success"] if b["quality_passed"])
        report.append(f"通过质量检测: {passed_count}/{len(results['success'])}")
        
        report_text = "\n".join(report)
        
        report_file = self.LOG_DIR / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        log_file = self.LOG_DIR / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(self.session_log, f, ensure_ascii=False, indent=2)
        
        return report_text
    
    def get_data_summary(self) -> Dict:
        txt_files = list(self.DATA_DIR.glob("*.txt"))
        
        summary = {
            "total_files": len(txt_files),
            "files": []
        }
        
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                char_count = len(content)
                chinese_chars = sum(1 for c in content if '\u4e00' <= c <= '\u9fff')
                
                summary["files"].append({
                    "filename": txt_file.name,
                    "char_count": char_count,
                    "chinese_chars": chinese_chars,
                    "size_kb": txt_file.stat().st_size // 1024
                })
            except Exception as e:
                summary["files"].append({
                    "filename": txt_file.name,
                    "error": str(e)
                })
        
        return summary


def main():
    print("=" * 60)
    print("图书文本数据采集管理器")
    print("=" * 60)
    
    collector = BookDataCollector()
    
    print("\n数据源: Project Gutenberg")
    print("目标图书:")
    for book in BookDataCollector.GUTENBERG_BOOKS:
        status = "✓" if book["ebook_id"] else "?"
        print(f"  {status} {book['name']} - {book['author']}")
    
    print("\n" + "-" * 40)
    
    choice = input("是否开始采集？(y/n): ").strip().lower()
    
    if choice == 'y':
        results = collector.batch_download()
        report = collector.generate_report(results)
        print("\n" + report)
    else:
        summary = collector.get_data_summary()
        print(f"\n当前数据概览:")
        print(f"  总文件数: {summary['total_files']}")
        for f in summary['files']:
            print(f"  - {f['filename']}: {f.get('char_count', 'N/A'):,} 字符")


if __name__ == "__main__":
    main()
