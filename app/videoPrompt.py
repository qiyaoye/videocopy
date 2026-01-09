import asyncio
import os
from pathlib import Path
from typing import Optional
from volcenginesdkarkruntime import AsyncArk
from dotenv import load_dotenv


class VideoPromptGenerator:
    """视频提示词生成器，根据上传的视频生成用于视频生成的提示词"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        output_dir: str = "output/videoprompt",
    ):
        """
        初始化视频提示词生成器
        
        Args:
            api_key: API密钥，如果为 None 则从环境变量 ARK_API_KEY 读取（支持 .env 文件）
            base_url: API基础URL
            output_dir: 提示词输出目录，默认 "output/videoprompt"
        """
        load_dotenv()
        self.api_key = api_key or os.getenv("ARK_API_KEY")
        if not self.api_key:
            raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置或传入 api_key 参数")
        
        self.client = AsyncArk(base_url=base_url, api_key=self.api_key)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def generate_prompt_from_video(
        self,
        video_path: str,
        model: str = "doubao-seed-1-6-251015",
        additional_requirements: Optional[str] = None,
        video_fps: float = 0.3,
        save_file: bool = True,
    ) -> str:
        """
        根据上传的视频生成用于视频生成的提示词
        
        Args:
            video_path: 本地视频文件路径（支持 mp4, avi 等格式）
            model: 使用的模型ID，默认 doubao-seed-1-6-251015
            additional_requirements: 额外的需求描述，如视频长度、风格等
            video_fps: 视频采样帧率，默认 0.3（定义视频的采样fps）
            save_file: 是否保存提示词到文件，默认 True
            
        Returns:
            生成的视频提示词字符串
            
        Raises:
            FileNotFoundError: 当视频文件不存在时
            ValueError: 当任务失败时抛出异常
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        # 上传视频文件
        print("----- 上传视频文件 -----")
        with open(video_path, "rb") as f:
            file = await self.client.files.create(
                file=f,
                purpose="user_data",
                preprocess_configs={
                    "video": {
                        "fps": video_fps,  # 定义视频的采样fps
                    }
                }
            )
        print(f"视频已上传，文件ID: {file.id}")

        # 等待文件处理完成
        print("----- 等待文件处理完成 -----")
        await self.client.files.wait_for_processing(file.id)
        print(f"文件处理完成: {file.id}")

        # 构建提示词生成请求
        prompt_request = """
        
请深度拆解分析目标视频，为精准复刻该视频风格、内容逻辑的新视频生成详尽且适配生成工具的中文提示词。
核心要求：

1. 场景与视觉元素：精准描述核心场景（场景类型、空间布局）、人物（形象特征、着装风格、神态）、关键物体（形态、材质、色彩），明确主色调与整体氛围（如温馨治愈、科技冷峻、复古怀旧）；

2. 动态与镜头语言：完整梳理人物动作（幅度、节奏、连贯性）、物体运动轨迹，详细标注镜头运动逻辑（如推、拉、摇、移、跟拍、转场方式）及镜头类型（近景、远景、特写等）；

3. 环境与光影细节：清晰说明光线条件（自然光/人工光、光线强度、光影角度）、天气状况（如需）、背景环境层次（前景/中景/后景元素）及环境音效关联的视觉暗示（如雨天对应地面水渍反光）；

4. 节奏与风格定位：精准提炼视频节奏（快剪/舒缓、镜头切换频率）、风格属性（如电影感、短视频快节奏、动画卡通感、纪实风），明确风格化特征（如颗粒感、胶片滤镜、高饱和色调）；

5. 适配性与简洁度：保留所有复刻关键信息，剔除冗余描述；表述逻辑清晰，适配视频生成模型解析习惯，便于直接生成符合复刻需求的视频；

6. 格式规范：采用逗号分隔不同描述维度的核心要素，按“场景氛围+视觉元素+动态镜头+光影环境+节奏风格”的逻辑排序；

输出要求：仅输出最终提示词文本，无需任何额外解释、说明或格式标记。
"""

        if additional_requirements:
            prompt_request += f"\n\n额外需求：{additional_requirements}"

        # 调用模型生成提示词
        print("----- 生成视频提示词 -----")
        response = await self.client.responses.create(
            model=model,
            input=[
                {"role": "user", "content": [
                    {
                        "type": "input_video",
                        "file_id": file.id
                    },
                    {
                        "type": "input_text",
                        "text": prompt_request
                    }
                ]},
            ]
        )

        # 提取生成的提示词
        # 根据错误日志，响应结构为：
        # response.output 是一个列表，包含 ResponseOutputMessage
        # ResponseOutputMessage.content 是一个列表，包含 ResponseOutputText
        # ResponseOutputText.text 是提示词文本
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
            self._save_prompt(prompt, video_path)
        
        return prompt
    
    def _save_prompt(self, prompt: str, video_path: Path) -> Optional[Path]:
        """
        保存提示词到文件
        
        Args:
            prompt: 生成的提示词文本
            video_path: 原始视频文件路径，用于生成文件名
            
        Returns:
            保存的文件路径，如果保存失败则返回 None
        """
        try:
            # 基于视频文件名生成提示词文件名
            video_stem = video_path.stem
            prompt_filename = f"{video_stem}_prompt.txt"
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
        video_path: str,
        model: str = "doubao-seed-1-6-251015",
        additional_requirements: Optional[str] = None,
        video_fps: float = 0.3,
        save_file: bool = True,
    ) -> str:
        """
        同步方法：根据上传的视频生成用于视频生成的提示词
        
        Args:
            video_path: 本地视频文件路径（支持 mp4, avi 等格式）
            model: 使用的模型ID，默认 doubao-seed-1-6-251015
            additional_requirements: 额外的需求描述，如视频长度、风格等
            video_fps: 视频采样帧率，默认 0.3（定义视频的采样fps）
            save_file: 是否保存提示词到文件，默认 True
            
        Returns:
            生成的视频提示词字符串
        """
        return asyncio.run(self.generate_prompt_from_video(
            video_path=video_path,
            model=model,
            additional_requirements=additional_requirements,
            video_fps=video_fps,
            save_file=save_file
        ))


def main():
    """示例用法"""
    load_dotenv()
    
    # 使用项目中的视频文件
    video_path = "1.mp4"  # 视频文件路径
    
    # 可选的额外需求
    # additional_requirements = "视频时长约5秒，风格自然流畅，镜头缓慢移动"
    
    try:
        generator = VideoPromptGenerator()
        prompt = generator.generate_prompt(
            video_path=video_path,
            # additional_requirements=additional_requirements,
            video_fps=0.3  # 视频采样帧率
        )
        
        print("\n" + "="*50)
        print("生成的视频提示词：")
        print("="*50)
        print(prompt)
        print("="*50)
        
        return prompt
    except Exception as e:
        print(f"错误: {e}")
        raise


if __name__ == "__main__":
    main()