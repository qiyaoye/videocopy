import os
import time
from pathlib import Path
from typing import Optional, Union
from volcenginesdkarkruntime import Ark
from dotenv import load_dotenv
import requests



class VideoGenerator:
    """视频生成器类，用于生成视频并保存到本地"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        output_dir: str = "output/video",
    ):
        """
        初始化视频生成器
        
        Args:
            api_key: API密钥，如果为 None 则从环境变量 ARK_API_KEY 读取（支持 .env 文件）
            base_url: API基础URL
            output_dir: 视频输出目录
        """
        self.api_key = api_key or os.environ.get("ARK_API_KEY")
        if not self.api_key:
            raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置或传入 api_key 参数")
        
        self.client = Ark(base_url=base_url, api_key=self.api_key)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def upload_image(self, image_path: Union[str, Path], poll_interval: int = 2) -> Optional[str]:
        """
        上传图片文件并获取URL
        
        Args:
            image_path: 本地图片文件路径
            poll_interval: 轮询间隔（秒），默认 2
            
        Returns:
            图片URL，如果上传失败则返回 None
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        print(f"----- 上传图片文件: {image_path} -----")
        try:
            with open(image_path, "rb") as f:
                file = self.client.files.create(
                    file=f,
                    purpose="user_data",
                )
            print(f"图片已上传，文件ID: {file.id}")
            
            # 轮询等待文件处理完成
            print("----- 等待文件处理完成 -----")
            file_id = file.id
            max_attempts = 60  # 最多等待2分钟
            attempts = 0
            
            while attempts < max_attempts:
                file_info = self.client.files.get(file_id)
                
                # 检查文件状态
                status = getattr(file_info, "status", None)
                if status == "processed" or status == "succeeded":
                    print(f"文件处理完成: {file_id}")
                    break
                elif status == "failed":
                    print(f"文件处理失败: {file_id}")
                    return None
                else:
                    attempts += 1
                    if attempts < max_attempts:
                        print(f"文件处理中... ({attempts}/{max_attempts})")
                        time.sleep(poll_interval)
                    else:
                        print("警告: 文件处理超时")
                        return None
            
            # 获取文件URL
            file_info = self.client.files.get(file_id)
            image_url = None
            
            # 尝试多种方式获取URL
            if hasattr(file_info, "url"):
                image_url = file_info.url
            elif hasattr(file_info, "file_url"):
                image_url = file_info.file_url
            elif hasattr(file_info, "download_url"):
                image_url = file_info.download_url
            else:
                # 如果API没有直接返回URL，尝试从file对象获取
                if hasattr(file, "url"):
                    image_url = file.url
                elif hasattr(file, "file_url"):
                    image_url = file.file_url
            
            if not image_url:
                print("警告: 无法从文件信息中获取URL")
                return None
            
            print(f"----- 图片URL: {image_url} -----")
            return image_url
        except Exception as e:
            print(f"上传图片失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def generate_video(
        self,
        prompt: str,
        first_frame_url: str,
        model: str = "doubao-seedance-1-5-pro-251215",
        generate_audio: bool = True,
        poll_interval: int = 10,
        save_file: bool = True,
    ) -> dict:
        """
        根据提示词和首帧图片生成视频
        
        Args:
            prompt: 视频生成提示词
            first_frame_url: 首帧图片URL
            model: 使用的模型ID，默认 doubao-seedance-1-5-pro-251215
            generate_audio: 是否生成音频，默认 True
            poll_interval: 轮询间隔（秒），默认 10
            save_file: 是否自动保存视频文件，默认 True
        
        Returns:
            生成任务的最终结果
        
        Raises:
            ValueError: 当任务失败时抛出异常
        """
        # 创建生成任务
        print("----- 创建视频生成任务 -----")
        create_result = self.client.content_generation.tasks.create(
            model=model,
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": first_frame_url}},
            ],
            generate_audio=generate_audio,
        )
        print(f"任务ID: {create_result.id}")

        # 轮询查询任务状态
        print("----- 轮询任务状态 -----")
        task_id = create_result.id
        while True:
            get_result = self.client.content_generation.tasks.get(task_id=task_id)
            status = get_result.status

            if status == "succeeded":
                print("----- 任务成功完成 -----")
                if save_file:
                    self._save_video(get_result)
                return get_result
            elif status == "failed":
                error_msg = get_result.error if hasattr(get_result, "error") else "未知错误"
                print(f"----- 任务失败 -----")
                raise ValueError(f"视频生成失败: {error_msg}")
            else:
                print(f"当前状态: {status}，{poll_interval}秒后重试...")
                time.sleep(poll_interval)

    def _save_video(self, result: dict) -> Optional[Path]:
        """
        从生成结果中提取视频URL并保存到本地
        
        Args:
            result: 生成任务的结果对象
        
        Returns:
            保存的视频文件路径，如果保存失败则返回 None
        """
        # 尝试从结果中提取视频URL
        video_url = None
        if hasattr(result, "content") and hasattr(result.content, "video_url"):
            video_url = result.content.video_url
        elif hasattr(result, "content") and isinstance(result.content, dict):
            video_url = result.content.get("video_url")
        elif hasattr(result, "videos") and result.videos:
            video_url = result.videos[0].url if isinstance(result.videos, list) else result.videos.url
        elif hasattr(result, "video_url"):
            video_url = result.video_url
        elif hasattr(result, "output") and isinstance(result.output, dict):
            video_url = result.output.get("video_url") or result.output.get("url")

        if not video_url:
            print("警告: 未找到视频URL，无法保存视频")
            return None

        try:
            print(f"----- 下载视频: {video_url} -----")
            response = requests.get(video_url, stream=True)
            response.raise_for_status()

            # 生成文件名（使用任务ID和时间戳）
            task_id = result.id if hasattr(result, "id") else "video"
            filename = f"{task_id}_{int(time.time())}.mp4"
            file_path = self.output_dir / filename

            # 保存视频文件
            with open(file_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            print(f"----- 视频已保存到: {file_path} -----")
            return file_path
        except Exception as e:
            print(f"保存视频失败: {e}")
            return None


if __name__ == "__main__":
    load_dotenv()
    ark_api_key = os.environ.get("ARK_API_KEY")
    if not ark_api_key:
        raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置")
    
    # 示例用法
    prompt = "女孩抱着狐狸，女孩睁开眼，温柔地看向镜头，狐狸友善地抱着，镜头缓缓拉出，女孩的头发被风吹动，可以听到风声  --ratio adaptive  --dur 5"
    first_frame_url = "https://ark-project.tos-cn-beijing.volces.com/doc_image/i2v_foxrgirl.png"

    try:
        generator = VideoGenerator(api_key=ark_api_key)
        result = generator.generate_video(prompt, first_frame_url)
        print(f"生成结果: {result}")
    except Exception as e:
        print(f"错误: {e}")