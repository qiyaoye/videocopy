"""
图片提示词生成器
根据上传的图片生成用于图片生成的提示词/描述
"""
import asyncio
import os
from pathlib import Path
from typing import Optional
from volcenginesdkarkruntime import AsyncArk
from dotenv import load_dotenv


class ImagePromptGenerator:
    """图片提示词生成器，根据上传的图片生成用于图片生成的提示词"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        output_dir: str = "output/imageprompt",
    ):
        """
        初始化图片提示词生成器
        
        Args:
            api_key: API密钥，如果为 None 则从环境变量 ARK_API_KEY 读取（支持 .env 文件）
            base_url: API基础URL
            output_dir: 提示词输出目录，默认 "output/imageprompt"
        """
        load_dotenv()
        self.api_key = api_key or os.getenv("ARK_API_KEY")
        if not self.api_key:
            raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置或传入 api_key 参数")
        
        self.client = AsyncArk(base_url=base_url, api_key=self.api_key)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def generate_prompt_from_image(
        self,
        image_path: str,
        model: str = "doubao-seed-1-6-251015",
        additional_requirements: Optional[str] = None,
        save_file: bool = True,
    ) -> str:
        """
        根据上传的图片生成用于图片生成的提示词
        
        Args:
            image_path: 本地图片文件路径（支持 png, jpg, jpeg, webp 等格式）
            model: 使用的模型ID，默认 doubao-seed-1-6-251015
            additional_requirements: 额外的需求描述，如风格、细节要求等
            save_file: 是否保存提示词到文件，默认 True
            
        Returns:
            生成的图片提示词字符串
            
        Raises:
            FileNotFoundError: 当图片文件不存在时
            ValueError: 当任务失败时抛出异常
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        # 检查文件路径是否为绝对路径
        if image_path.is_absolute():
            local_path = str(image_path)
        else:
            # 如果是相对路径，转换为绝对路径
            local_path = str(image_path.resolve())
        
        # 构建提示词生成请求
        prompt_request = """
请深度分析这张图片，为精准复刻该图片风格、内容的新图片生成详尽且适配生成工具的中文提示词。
核心要求：

1. 场景与视觉元素：精准描述核心场景（场景类型、空间布局）、人物（形象特征、着装风格、神态、表情）、关键物体（形态、材质、色彩、位置），明确主色调与整体氛围（如温馨治愈、科技冷峻、复古怀旧、电影质感）；

2. 构图与视角：详细说明构图方式（如中心构图、三分法、对称构图）、拍摄视角（如俯视、仰视、平视、鸟瞰）、景深效果（如浅景深、深景深）；

3. 光线与色彩：清晰说明光线条件（自然光/人工光、光线强度、光影角度、光源方向）、色彩调性（如暖色调、冷色调、高饱和度、低饱和度、对比度）、光影效果（如柔和、强烈、戏剧性）；

4. 风格与质感：精准提炼风格属性（如写实、插画、概念艺术、电影感、杂志封面、广告风格），明确风格化特征（如胶片感、油画感、水彩感、数字艺术），描述材质质感（如金属、布料、玻璃、木纹）；

5. 细节与氛围：详细描述关键细节（如纹理、图案、装饰元素）、整体氛围（如神秘、宁静、活力、优雅），以及情感表达（如温暖、冷酷、梦幻）；

6. 适配性与简洁度：保留所有复刻关键信息，剔除冗余描述；表述逻辑清晰，适配图片生成模型解析习惯，便于直接生成符合复刻需求的图片；

7. 格式规范：采用逗号分隔不同描述维度的核心要素，按"场景氛围+视觉元素+构图视角+光线色彩+风格质感+细节氛围+技术参数"的逻辑排序；

8. 技术参数补充：必含核心参数提示（如画面比例--ratio、分辨率、风格强度等），可根据图片特征补充镜头类型、光圈等可选参数提示。

输出要求：仅输出最终提示词文本，无需任何额外解释、说明或格式标记。
"""

        if additional_requirements:
            prompt_request += f"\n\n额外需求：{additional_requirements}"

        # 调用模型生成提示词
        print("----- 上传图片并生成提示词 -----")
        print(f"图片路径: {local_path}")
        
        try:
            response = await self.client.responses.create(
                model=model,
                input=[
                    {"role": "user", "content": [
                        {
                            "type": "input_image",
                            "image_url": f"file://{local_path}"
                        },
                        {
                            "type": "input_text",
                            "text": prompt_request
                        }
                    ]},
                ]
            )
        except Exception as e:
            print(f"API调用失败: {e}")
            raise ValueError(f"生成提示词失败: {e}")

        # 提取生成的提示词
        # 根据API响应结构，提取文本内容
        prompt = None
        
        if hasattr(response, "output") and isinstance(response.output, list):
            # 遍历 output 列表，查找 ResponseOutputMessage (type='message')
            for item in response.output:
                # 使用 getattr 安全获取 type 属性
                item_type = getattr(item, "type", None)
                # 检查是否是消息类型
                if item_type == "message":
                    # 检查是否有 content 属性且为列表
                    item_content = getattr(item, "content", None)
                    if item_content and isinstance(item_content, list):
                        # 遍历 content 列表，查找输出文本 (type='output_text')
                        for content_item in item_content:
                            content_type = getattr(content_item, "type", None)
                            if content_type == "output_text":
                                # 提取文本内容
                                text_content = getattr(content_item, "text", None)
                                if text_content:
                                    prompt = text_content
                                    break
                # 如果找到了提示词，跳出外层循环
                if prompt:
                    break

        # 如果以上方法未找到，尝试其他可能的格式
        if not prompt:
            # 尝试直接从 response 中获取 text 属性
            text_attr = getattr(response, "text", None)
            if text_attr:
                prompt = text_attr
        
        if not prompt:
            # 尝试更通用的方式：遍历所有可能的属性
            if hasattr(response, "output") and isinstance(response.output, list):
                for item in response.output:
                    # 尝试直接访问 content 属性
                    if hasattr(item, "content"):
                        content = item.content
                        if isinstance(content, list):
                            for content_item in content:
                                # 尝试多种方式获取文本
                                for attr_name in ["text", "content", "message"]:
                                    if hasattr(content_item, attr_name):
                                        text = getattr(content_item, attr_name)
                                        if text and isinstance(text, str):
                                            prompt = text
                                            break
                                    if prompt:
                                        break
                        elif isinstance(content, str):
                            prompt = content
                    if prompt:
                        break
        
        if not prompt:
            print(f"警告: 无法从响应中提取提示词")
            print(f"响应类型: {type(response)}")
            if hasattr(response, "output"):
                print(f"output 类型: {type(response.output)}")
                if isinstance(response.output, list):
                    print(f"output 列表长度: {len(response.output)}")
                    for idx, item in enumerate(response.output):
                        item_type = getattr(item, "type", "N/A")
                        item_content = getattr(item, "content", "N/A")
                        print(f"  output[{idx}]: type={item_type}")
                        if isinstance(item_content, list):
                            for c_idx, c_item in enumerate(item_content):
                                c_type = getattr(c_item, "type", "N/A")
                                c_text = getattr(c_item, "text", "N/A")
                                print(f"    content[{c_idx}]: type={c_type}, text={c_text}")
            raise ValueError("无法生成提示词，请检查API响应")

        print("----- 提示词生成完成 -----")
        prompt = prompt.strip()
        
        # 保存提示词到文件
        if save_file:
            self._save_prompt(prompt, image_path)
        
        return prompt
    
    def _save_prompt(self, prompt: str, image_path: Path) -> Optional[Path]:
        """
        保存提示词到文件
        
        Args:
            prompt: 生成的提示词文本
            image_path: 原始图片文件路径，用于生成文件名
            
        Returns:
            保存的文件路径，如果保存失败则返回 None
        """
        try:
            # 基于图片文件名生成提示词文件名
            image_stem = image_path.stem
            prompt_filename = f"{image_stem}_prompt.txt"
            prompt_path = self.output_dir / prompt_filename
            
            # 保存提示词
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write(prompt)
            
            print(f"----- 提示词已保存到: {prompt_path} -----")
            return prompt_path
        except Exception as e:
            print(f"保存提示词失败: {e}")
            return None

    def generate_prompt(
        self,
        image_path: str,
        model: str = "doubao-seed-1-6-251015",
        additional_requirements: Optional[str] = None,
        save_file: bool = True,
    ) -> str:
        """
        同步方法：根据上传的图片生成用于图片生成的提示词
        
        Args:
            image_path: 本地图片文件路径（支持 png, jpg, jpeg, webp 等格式）
            model: 使用的模型ID，默认 doubao-seed-1-6-251015
            additional_requirements: 额外的需求描述，如风格、细节要求等
            save_file: 是否保存提示词到文件，默认 True
            
        Returns:
            生成的图片提示词字符串
        """
        return asyncio.run(self.generate_prompt_from_image(
            image_path=image_path,
            model=model,
            additional_requirements=additional_requirements,
            save_file=save_file
        ))


def main():
    """示例用法"""
    load_dotenv()
    
    # 使用项目中的图片文件
    image_path = "output/frames/1_first_frame.jpg"  # 图片文件路径（示例）
    
    # 可选的额外需求
    # additional_requirements = "风格偏向电影感，色调偏暖，增加一些戏剧性光影"
    
    try:
        generator = ImagePromptGenerator()
        prompt = generator.generate_prompt(
            image_path=image_path,
            # additional_requirements=additional_requirements,
        )
        
        print("\n" + "="*50)
        print("生成的图片提示词：")
        print("="*50)
        print(prompt)
        print("="*50)
        
        return prompt
    except FileNotFoundError as e:
        print(f"错误: 图片文件不存在，请检查路径: {e}")
        print("提示: 请先运行视频分割功能生成首帧图片，或使用其他图片路径")
    except Exception as e:
        print(f"错误: {e}")
        raise


if __name__ == "__main__":
    main()
