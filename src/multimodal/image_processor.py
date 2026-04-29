"""
多模态图片处理模块
"""
import base64
import json
import io
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict

import requests

logger = logging.getLogger(__name__)

try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

VLM_PROMPT = """请详细描述这张教材图片的内容。要求：
1. 说明图片展示的主要内容和知识点
2. 描述图中的关键视觉特征（如颜色、形状、布局等）
3. 如果图中有文字标注，请转录关键文字
4. 如果是地图、图表或示意图，请描述其展示的信息
5. 用简洁的中文描述，100-200字"""

MAX_IMAGE_SIZE_MB = 2


@dataclass
class ImageDescription:
    image_path: str
    source_pdf: str
    source_page: int
    description: str
    image_type: str = "embedded"
    subject: str = ""
    grade: str = ""
    publisher: str = ""


class ImageProcessor:

    def __init__(self, api_key: str = "", base_url: str = "",
                 vl_model: str = "", detail: str = "low",
                 max_workers: int = 5):
        self.api_key = api_key
        self.base_url = base_url
        self.vl_model = vl_model
        self.detail = detail
        self.max_workers = max(1, min(max_workers, 10))
        self._existing_descriptions: Dict[str, ImageDescription] = {}
        self._progress_counter = 0
        self._progress_lock = __import__('threading').Lock()

    def _get_vlm_config(self) -> dict:
        api_key = self.api_key
        base_url = self.base_url
        vl_model = self.vl_model
        detail = self.detail
        if not api_key or not base_url:
            try:
                from config import SILICONFLOW_CONFIG
                api_key = api_key or SILICONFLOW_CONFIG.get("api_key", "")
                base_url = base_url or SILICONFLOW_CONFIG.get("base_url", "")
                vl_model = vl_model or SILICONFLOW_CONFIG.get("vl_model", "")
                detail = detail or SILICONFLOW_CONFIG.get("detail", "low")
            except Exception:
                pass
        return {
            "api_key": api_key,
            "base_url": base_url,
            "vl_model": vl_model,
            "detail": detail,
        }

    def render_pages_from_image_pdf(self, pdf_path: Path, output_dir: Path,
                                     dpi: int = 200, sample_rate: int = 1) -> Dict:
        if not PYMUPDF_AVAILABLE:
            logger.error("PyMuPDF未安装，无法渲染PDF页面")
            return {"total_pages": 0, "rendered_pages": 0, "image_paths": []}
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        image_paths = []
        total_pages = 0
        rendered_pages = 0
        try:
            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)
            for page_num in range(total_pages):
                if sample_rate > 1 and page_num % sample_rate != 0:
                    continue
                page = doc[page_num]
                zoom = dpi / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                img_filename = f"{pdf_path.stem}_p{page_num+1}_render.png"
                img_path = output_dir / img_filename
                pix.save(str(img_path))
                image_paths.append(str(img_path))
                rendered_pages += 1
            doc.close()
        except Exception as e:
            logger.error(f"PDF渲染失败 {pdf_path.name}: {e}")
        logger.info(f"渲染完成: {pdf_path.name}, 总页数={total_pages}, 渲染页数={rendered_pages}")
        return {"total_pages": total_pages, "rendered_pages": rendered_pages, "image_paths": image_paths}

    def _image_to_rgb(self, image_path: str):
        if PIL_AVAILABLE:
            try:
                img = Image.open(image_path)
                img.load()
                if img.mode in ('RGBA', 'LA', 'PA'):
                    bg = Image.new('RGB', img.size, (255, 255, 255))
                    bg.paste(img, mask=img.split()[-1])
                    return bg
                elif img.mode != 'RGB':
                    return img.convert('RGB')
                return img
            except Exception:
                pass
        if PYMUPDF_AVAILABLE:
            try:
                with open(image_path, 'rb') as f:
                    imgdata = f.read()
                pix = fitz.Pixmap(imgdata)
                if pix.alpha:
                    pix = fitz.Pixmap(pix, 0)
                if pix.n != 3:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                    if pix.alpha:
                        pix = fitz.Pixmap(pix, 0)
                img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                return img
            except Exception as e:
                logger.debug(f"PyMuPDF转换失败 {Path(image_path).name}: {e}")
        return None

    def compress_image_for_api(self, image_path: str,
                                max_size_mb: float = MAX_IMAGE_SIZE_MB) -> str:
        path = Path(image_path)
        ext = path.suffix.lower()
        max_bytes = max_size_mb * 1024 * 1024
        needs_convert = ext not in ('.jpg', '.jpeg', '.png') or not PIL_AVAILABLE

        if not needs_convert:
            file_size = path.stat().st_size
            if file_size <= max_bytes:
                with open(path, 'rb') as f:
                    return base64.b64encode(f.read()).decode('utf-8')

        img = self._image_to_rgb(image_path)
        if img is not None:
            quality = 85
            while quality > 30:
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=quality)
                if buf.tell() <= max_bytes:
                    return base64.b64encode(buf.getvalue()).decode('utf-8')
                quality -= 10
            max_dim = 1024
            while max_dim > 400:
                img_copy = img.copy()
                img_copy.thumbnail((max_dim, max_dim), Image.LANCZOS)
                buf = io.BytesIO()
                img_copy.save(buf, format='JPEG', quality=60)
                if buf.tell() <= max_bytes:
                    return base64.b64encode(buf.getvalue()).decode('utf-8')
                max_dim -= 200

        with open(path, 'rb') as f:
            raw = f.read()
        if len(raw) > max_bytes:
            logger.warning(f"图片无法压缩至目标大小，原始{len(raw)/1024/1024:.1f}MB > {max_size_mb}MB: {path.name}")
        return base64.b64encode(raw).decode('utf-8')

    def generate_image_description(self, image_path: str, prompt: str = None,
                                     max_retries: int = 3) -> str:
        config = self._get_vlm_config()
        api_key = config["api_key"]
        base_url = config["base_url"]
        vl_model = config["vl_model"]
        detail = config["detail"]

        if not api_key or not base_url:
            logger.warning("VLM配置缺失，使用降级描述")
            return self._fallback_description(image_path)

        try:
            img_b64 = self.compress_image_for_api(image_path)
        except Exception as e:
            logger.error(f"图片压缩失败 {Path(image_path).name}: {e}")
            return self._fallback_description(image_path)

        ext = Path(image_path).suffix.lstrip('.')
        if ext == 'png':
            mime_type = "image/png"
        else:
            mime_type = "image/jpeg"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        payload = {
            "model": vl_model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {
                        "url": f"data:{mime_type};base64,{img_b64}",
                        "detail": detail
                    }},
                    {"type": "text", "text": prompt or VLM_PROMPT}
                ]
            }],
            "max_tokens": 512,
            "temperature": 0.3
        }

        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=180
                )
                data = resp.json()

                if resp.status_code == 200 and "choices" in data:
                    content = data["choices"][0]["message"]["content"]
                    if content and content.strip():
                        return content.strip()
                    else:
                        logger.warning(f"VLM返回空内容: {Path(image_path).name}")
                        return self._fallback_description(image_path)
                elif resp.status_code == 429:
                    wait_time = min(2 ** attempt * 2, 30)
                    logger.warning(f"速率限制 {Path(image_path).name}, 等待{wait_time}s (尝试{attempt+1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                elif resp.status_code >= 500:
                    wait_time = min(2 ** attempt * 5, 60)
                    logger.warning(f"服务端错误 {resp.status_code} {Path(image_path).name}, 等待{wait_time}s (尝试{attempt+1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                else:
                    err_msg = data.get("error", {}).get("message", str(data))
                    logger.error(f"VLM API错误 {Path(image_path).name}: {err_msg[:100]}")
                    return self._fallback_description(image_path)

            except requests.exceptions.Timeout:
                logger.warning(f"VLM请求超时 {Path(image_path).name} (尝试{attempt+1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                return self._fallback_description(image_path)
            except Exception as e:
                logger.error(f"VLM描述生成失败 {Path(image_path).name}: {e}")
                return self._fallback_description(image_path)

        logger.error(f"VLM重试耗尽 {Path(image_path).name}")
        return self._fallback_description(image_path)

    def _fallback_description(self, image_path: str) -> str:
        path = Path(image_path)
        name = path.stem
        parts = name.split("_p")
        page_info = ""
        if len(parts) > 1:
            page_info = f"，位于第{parts[1].split('_')[0]}页"
        return f"教材图片{page_info}，文件名：{name}"

    def _load_existing_descriptions(self, output_file: Path) -> None:
        if output_file.exists():
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for item in data:
                    key = item.get("image_path", "")
                    if key:
                        self._existing_descriptions[key] = ImageDescription(
                            image_path=item["image_path"],
                            source_pdf=item.get("source_pdf", ""),
                            source_page=item.get("source_page", 0),
                            description=item.get("description", ""),
                            image_type=item.get("image_type", "embedded"),
                            subject=item.get("subject", ""),
                            grade=item.get("grade", ""),
                            publisher=item.get("publisher", ""),
                        )
                logger.info(f"加载已有描述 {len(self._existing_descriptions)} 条")
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(f"加载已有描述失败: {e}")

    def batch_generate_descriptions(self, image_infos: List[Dict],
                                     output_file: str,
                                     max_workers: int = None,
                                     force_regenerate: bool = False) -> List[ImageDescription]:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if force_regenerate:
            self._existing_descriptions = {}
            pending = list(image_infos)
            descriptions = []
        else:
            self._load_existing_descriptions(output_path)
            descriptions: List[ImageDescription] = list(self._existing_descriptions.values())
            existing_paths = set(self._existing_descriptions.keys())
            pending = []
            for info in image_infos:
                img_path = info.get("image_path", "")
                if img_path and img_path not in existing_paths:
                    pending.append(info)

        if not pending:
            logger.info("所有图片描述已生成，无需处理")
            return descriptions
        logger.info(f"待处理图片: {len(pending)}, 已有描述: {len(self._existing_descriptions)}")

        workers = max_workers or self.max_workers
        new_descriptions = []
        self._progress_counter = 0
        total = len(pending)
        save_interval = max(50, min(500, total // 20))
        start_time = time.time()

        if workers > 1 and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {}
                for info in pending:
                    future = executor.submit(self._process_single_image, info)
                    futures[future] = info
                for future in as_completed(futures):
                    try:
                        desc = future.result()
                        if desc:
                            new_descriptions.append(desc)
                    except Exception as e:
                        logger.error(f"图片处理异常: {e}")
                    with self._progress_lock:
                        self._progress_counter += 1
                        count = self._progress_counter
                    if count % save_interval == 0 or count == total:
                        self._save_descriptions(descriptions + new_descriptions, output_path)
                        elapsed = time.time() - start_time
                        rate = count / elapsed if elapsed > 0 else 0
                        eta = (total - count) / rate if rate > 0 else 0
                        real = sum(1 for d in new_descriptions if not d.description.startswith("教材图片"))
                        fb = len(new_descriptions) - real
                        logger.info(f"进度: {count}/{total} ({count/total*100:.1f}%) | VLM:{real} 降级:{fb} | {rate:.1f}张/s | ETA:{eta/3600:.1f}h")
        else:
            for i, info in enumerate(pending):
                desc = self._process_single_image(info)
                if desc:
                    new_descriptions.append(desc)
                if (i + 1) % save_interval == 0 or (i + 1) == total:
                    self._save_descriptions(descriptions + new_descriptions, output_path)
                    elapsed = time.time() - start_time
                    rate = (i + 1) / elapsed if elapsed > 0 else 0
                    eta = (total - i - 1) / rate if rate > 0 else 0
                    real = sum(1 for d in new_descriptions if not d.description.startswith("教材图片"))
                    fb = len(new_descriptions) - real
                    logger.info(f"进度: {i+1}/{total} ({(i+1)/total*100:.1f}%) | VLM:{real} 降级:{fb} | {rate:.1f}张/s | ETA:{eta/3600:.1f}h")

        all_descriptions = descriptions + new_descriptions
        self._save_descriptions(all_descriptions, output_path)
        elapsed = time.time() - start_time
        logger.info(f"图片描述生成完成: 新增{len(new_descriptions)}, 总计{len(all_descriptions)}, 耗时{elapsed/3600:.1f}h")
        return all_descriptions

    def _process_single_image(self, info: Dict) -> Optional[ImageDescription]:
        image_path = info.get("image_path", "")
        if not image_path or not Path(image_path).exists():
            return None
        description = self.generate_image_description(image_path)
        return ImageDescription(
            image_path=image_path,
            source_pdf=info.get("source_pdf", ""),
            source_page=info.get("source_page", 0),
            description=description,
            image_type=info.get("image_type", "embedded"),
            subject=info.get("subject", ""),
            grade=info.get("grade", ""),
            publisher=info.get("publisher", ""),
        )

    def _save_descriptions(self, descriptions: List[ImageDescription], output_path: Path):
        data = [asdict(d) for d in descriptions]
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    MIN_IMAGE_BYTES = 10240
    MAX_IMAGES_PER_PAGE = 3

    def extract_images_with_mapping(self, pdf_path: Path, output_dir: Path,
                                    grade: str = "", subject: str = "",
                                    publisher: str = "",
                                    min_bytes: int = None,
                                    max_per_page: int = None) -> Dict:
        if not PYMUPDF_AVAILABLE:
            return {"image_paths": [], "image_mapping": []}
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        image_paths = []
        image_mapping = []
        min_bytes = min_bytes or self.MIN_IMAGE_BYTES
        max_per_page = max_per_page or self.MAX_IMAGES_PER_PAGE
        try:
            doc = fitz.open(str(pdf_path))
            for page_num in range(len(doc)):
                page = doc[page_num]
                images = page.get_images(full=True)
                page_count = 0
                for img_idx, img_info in enumerate(images):
                    if page_count >= max_per_page:
                        break
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        if base_image is None:
                            continue
                        image_bytes = base_image["image"]
                        image_ext = base_image.get("ext", "png")
                        if len(image_bytes) < min_bytes:
                            continue
                        img_filename = f"{pdf_path.stem}_p{page_num+1}_img{img_idx+1}.{image_ext}"
                        img_path = output_dir / img_filename
                        with open(img_path, 'wb') as f:
                            f.write(image_bytes)
                        rel_path = str(img_path)
                        image_paths.append(rel_path)
                        image_mapping.append({
                            "image_path": rel_path,
                            "source_pdf": pdf_path.name,
                            "source_page": page_num + 1,
                            "image_type": "embedded",
                            "subject": subject,
                            "grade": grade,
                            "publisher": publisher,
                        })
                        page_count += 1
                    except Exception as e:
                        logger.debug(f"图片提取失败 xref={xref}: {e}")
                        continue
            doc.close()
        except Exception as e:
            logger.warning(f"图片提取异常 {pdf_path.name}: {e}")
        return {"image_paths": image_paths, "image_mapping": image_mapping, "total_extracted": len(image_paths)}
