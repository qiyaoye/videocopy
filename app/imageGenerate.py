import os
import time
from pathlib import Path
from typing import Optional, Literal
from volcenginesdkarkruntime import Ark
from dotenv import load_dotenv
import requests


class ImageGenerator:
    """图片生成器类，用于根据文本提示词生成图片并保存到本地"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        output_dir: str = "output/images",
    ):
        """
        初始化图片生成器
        
        Args:
            api_key: API密钥，如果为 None 则从环境变量 ARK_API_KEY 读取（支持 .env 文件）
            base_url: API基础URL
            output_dir: 图片输出目录
        """
        load_dotenv()
        self.api_key = api_key or os.getenv("ARK_API_KEY")
        if not self.api_key:
            raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置或传入 api_key 参数")
        
        self.client = Ark(base_url=base_url, api_key=self.api_key)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_image(
        self,
        prompt: str,
        model: str = "doubao-seedream-4-5-251128",
        size: Literal["1:1", "16:9", "9:16", "4:3", "3:4", "2K"] = "2K",
        response_format: Literal["url", "b64_json"] = "url",
        watermark: bool = False,
        save_file: bool = True,
        filename: Optional[str] = None,
    ) -> dict:
        """
        根据文本提示词生成图片
        
        Args:
            prompt: 图片生成提示词
            model: 使用的模型ID，默认 doubao-seedream-4-5-251128
            size: 图片尺寸，可选值: "1:1", "16:9", "9:16", "4:3", "3:4", "2K"，默认 "2K"
            response_format: 响应格式，"url" 返回URL，"b64_json" 返回base64编码，默认 "url"
            watermark: 是否添加水印，默认 False
            save_file: 是否自动保存图片文件，默认 True
            filename: 保存的文件名（不含扩展名），如果为 None 则自动生成
            
        Returns:
            包含生成结果的字典:
            {
                'url': 图片URL（如果 response_format="url"）,
                'b64_json': base64编码的图片（如果 response_format="b64_json"）,
                'saved_path': 保存的本地文件路径（如果 save_file=True）,
                'model': 使用的模型ID,
                'prompt': 使用的提示词
            }
        
        Raises:
            ValueError: 当生成失败时抛出异常
        """
        print("----- 开始生成图片 -----")
        print(f"提示词: {prompt[:100]}..." if len(prompt) > 100 else f"提示词: {prompt}")
        print(f"模型: {model}, 尺寸: {size}")
        
        try:
            # 调用API生成图片
            images_response = self.client.images.generate(
                model=model,
                prompt=prompt,
                size=size,
                response_format=response_format,
                watermark=watermark,
            )
            
            result = {
                'model': model,
                'prompt': prompt,
                'size': size,
                'url': None,
                'b64_json': None,
                'saved_path': None,
            }
            
            # 提取生成的图片数据
            if hasattr(images_response, 'data') and images_response.data:
                image_data = images_response.data[0]
                
                if response_format == "url":
                    if hasattr(image_data, 'url'):
                        result['url'] = image_data.url
                    elif hasattr(image_data, 'image_url'):
                        result['url'] = image_data.image_url
                    print(f"----- 图片生成成功，URL: {result['url']} -----")
                elif response_format == "b64_json":
                    if hasattr(image_data, 'b64_json'):
                        result['b64_json'] = image_data.b64_json
                    print("----- 图片生成成功（base64格式）-----")
            else:
                raise ValueError("API响应中没有找到图片数据")
            
            # 保存图片到本地
            if save_file:
                if response_format == "url" and result['url']:
                    saved_path = self._save_image_from_url(result['url'], filename)
                    result['saved_path'] = saved_path
                elif response_format == "b64_json" and result['b64_json']:
                    saved_path = self._save_image_from_b64(result['b64_json'], filename)
                    result['saved_path'] = saved_path
            
            return result
            
        except Exception as e:
            print(f"----- 图片生成失败 -----")
            print(f"错误: {e}")
            raise ValueError(f"图片生成失败: {e}")

    def _save_image_from_url(
        self,
        image_url: str,
        filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        从URL下载图片并保存到本地
        
        Args:
            image_url: 图片URL
            filename: 保存的文件名（不含扩展名），如果为 None 则自动生成
            
        Returns:
            保存的图片文件路径，如果保存失败则返回 None
        """
        try:
            print(f"----- 下载图片: {image_url} -----")
            response = requests.get(image_url, stream=True)
            response.raise_for_status()
            
            # 确定文件扩展名
            content_type = response.headers.get('content-type', '')
            if 'jpeg' in content_type or 'jpg' in content_type:
                ext = 'jpg'
            elif 'png' in content_type:
                ext = 'png'
            elif 'webp' in content_type:
                ext = 'webp'
            else:
                ext = 'jpg'  # 默认使用jpg
            
            # 生成文件名
            if filename is None:
                filename = f"generated_{int(time.time())}"
            file_path = self.output_dir / f"{filename}.{ext}"
            
            # 保存图片文件
            with open(file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"----- 图片已保存到: {file_path} -----")
            return file_path
        except Exception as e:
            print(f"保存图片失败: {e}")
            return None

    def _save_image_from_b64(
        self,
        b64_json: str,
        filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        从base64编码保存图片到本地
        
        Args:
            b64_json: base64编码的图片数据
            filename: 保存的文件名（不含扩展名），如果为 None 则自动生成
            
        Returns:
            保存的图片文件路径，如果保存失败则返回 None
        """
        try:
            import base64
            
            # 解码base64数据
            image_data = base64.b64decode(b64_json)
            
            # 生成文件名
            if filename is None:
                filename = f"generated_{int(time.time())}"
            file_path = self.output_dir / f"{filename}.png"
            
            # 保存图片文件
            with open(file_path, "wb") as f:
                f.write(image_data)
            
            print(f"----- 图片已保存到: {file_path} -----")
            return file_path
        except Exception as e:
            print(f"保存图片失败: {e}")
            return None


if __name__ == "__main__":
    load_dotenv()
    
    # 示例用法
    prompt = "充满活力的特写编辑肖像，模特眼神犀利，头戴雕塑感帽子，色彩拼接丰富，眼部焦点锐利，景深较浅，具有Vogue杂志封面的美学风格，采用中画幅拍摄，工作室灯光效果强烈。"
    
    try:
        generator = ImageGenerator()
        result = generator.generate_image(
            prompt=prompt,
            model="doubao-seedream-4-5-251128",
            size="2K",
            response_format="url",
            watermark=False,
            save_file=True,
        )
        
        print("\n生成结果:")
        print(f"  图片URL: {result['url']}")
        print(f"  保存路径: {result['saved_path']}")
        print(f"  模型: {result['model']}")
        print(f"  尺寸: {result['size']}")
        
    except Exception as e:
        print(f"错误: {e}")
