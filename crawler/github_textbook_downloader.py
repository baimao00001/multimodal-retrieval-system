"""
GitHub 教材下载程序

功能：从GitHub ChinaTextbook仓库下载中小学教材
版权：公开的教育资源
"""

import os
import json
import time
import subprocess
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextbookDownloader:
    GITHUB_REPO = "https://github.com/TapXWorld/ChinaTextbook.git"
    
    CATEGORIES = {
        "小学数学": "chinese/primary/sx",
        "初中数学": "chinese/middle/sx",
        "高中数学": "chinese/high/sx",
        "大学数学": "math",
    }
    
    def __init__(self, output_dir: str = None):
        if output_dir is None:
            self.output_dir = Path(__file__).parent.parent / "data" / "textbooks"
        else:
            self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = self.output_dir / "download_log.json"
        self.logs = self._load_logs()
        
    def _load_logs(self) -> List[Dict]:
        if self.log_file.exists():
            try:
                with open(self.log_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return []
        return []
    
    def _save_log(self, action: str, details: Dict):
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            **details
        }
        self.logs.append(log_entry)
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(self.logs, f, ensure_ascii=False, indent=2)
    
    def clone_repository(self) -> bool:
        if (self.output_dir / "ChinaTextbook").exists():
            logger.info("仓库已存在，跳过克隆")
            return True
        
        logger.info(f"正在克隆仓库: {self.GITHUB_REPO}")
        
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", self.GITHUB_REPO, str(self.output_dir / "ChinaTextbook")],
                capture_output=True,
                text=True,
                timeout=600
            )
            
            if result.returncode == 0:
                logger.info("仓库克隆成功")
                self._save_log("clone_success", {"repo": self.GITHUB_REPO})
                return True
            else:
                logger.error(f"克隆失败: {result.stderr}")
                self._save_log("clone_error", {"error": result.stderr})
                return False
                
        except Exception as e:
            logger.error(f"克隆异常: {str(e)}")
            self._save_log("clone_error", {"error": str(e)})
            return False
    
    def download_category(self, category: str) -> List[str]:
        if category not in self.CATEGORIES:
            logger.error(f"未知的分类: {category}")
            return []
        
        category_path = self.output_dir / "ChinaTextbook" / self.CATEGORIES[category]
        
        if not category_path.exists():
            logger.error(f"分类路径不存在: {category_path}")
            return []
        
        pdf_files = list(category_path.rglob("*.pdf"))
        
        logger.info(f"找到 {len(pdf_files)} 个PDF文件: {category}")
        
        downloaded = []
        for pdf_file in pdf_files:
            relative_path = pdf_file.relative_to(self.output_dir / "ChinaTextbook")
            target_path = self.output_dir / category / relative_path.name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            
            if target_path.exists():
                logger.info(f"文件已存在: {target_path.name}")
                downloaded.append(str(target_path))
                continue
            
            try:
                import shutil
                shutil.copy2(pdf_file, target_path)
                logger.info(f"已复制: {target_path.name}")
                downloaded.append(str(target_path))
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"复制失败: {e}")
        
        self._save_log("download_category", {
            "category": category,
            "downloaded_count": len(downloaded)
        })
        
        return downloaded
    
    def get_statistics(self) -> Dict:
        categories = {}
        
        for category in self.CATEGORIES.keys():
            category_dir = self.output_dir / category
            if category_dir.exists():
                pdf_count = len(list(category_dir.glob("*.pdf")))
                categories[category] = pdf_count
            else:
                categories[category] = 0
        
        return {
            "categories": categories,
            "total_pdfs": sum(categories.values())
        }
    
    def list_available_files(self) -> Dict:
        repo_path = self.output_dir / "ChinaTextbook"
        
        if not repo_path.exists():
            return {"error": "仓库未下载"}
        
        available = {}
        
        for category, path_suffix in self.CATEGORIES.items():
            category_path = repo_path / path_suffix
            
            if category_path.exists():
                pdf_files = list(category_path.rglob("*.pdf"))
                available[category] = {
                    "count": len(pdf_files),
                    "files": [f.name for f in pdf_files[:10]]
                }
            else:
                available[category] = {"count": 0, "files": []}
        
        return available


def main():
    print("=" * 60)
    print("GitHub 教材下载程序")
    print("=" * 60)
    
    downloader = TextbookDownloader()
    
    print("\n可用分类:")
    for i, (category, path) in enumerate(TextbookDownloader.CATEGORIES.items(), 1):
        print(f"{i}. {category}")
    
    choice = input("\n请选择要下载的分类 (输入数字, 0为全部): ").strip()
    
    if choice == '0':
        print("\n正在克隆仓库（可能需要几分钟）...")
        if downloader.clone_repository():
            for category in TextbookDownloader.CATEGORIES.keys():
                print(f"\n下载 {category}...")
                downloader.download_category(category)
    else:
        try:
            idx = int(choice) - 1
            category = list(TextbookDownloader.CATEGORIES.keys())[idx]
            
            print(f"\n正在克隆仓库...")
            if downloader.clone_repository():
                print(f"\n下载 {category}...")
                downloader.download_category(category)
        except (ValueError, IndexError):
            print("无效选择")
    
    stats = downloader.get_statistics()
    print(f"\n统计信息:")
    for category, count in stats['categories'].items():
        print(f"  {category}: {count} 个文件")
    print(f"  总计: {stats['total_pdfs']} 个文件")


if __name__ == "__main__":
    main()
