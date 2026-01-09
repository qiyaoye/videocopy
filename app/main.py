"""
视频复制主程序
根据现有视频重新生成新视频，串联视频理解和视频生成两个流程
"""
import os
import sys
import subprocess
import json
from pathlib import Path
from typing import Optional, Union
from dotenv import load_dotenv

# 添加项目根目录到路径，以便导入app模块
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from app.videoPrompt import VideoPromptGenerator
from app.videoGenerate import VideoGenerator
from app.split import VideoSplitter
from app.imagePrompt import ImagePromptGenerator
from app.imageGenerate import ImageGenerator
from app.asr import ASR
from app.chatprompt import ChatPrompt
from app.prompt import prompt as prompt_template


def get_video_duration(video_path: Union[str, Path]) -> Optional[float]:
    """
    获取视频时长（秒）
    
    Args:
        video_path: 视频文件路径
        
    Returns:
        视频时长（秒），如果获取失败则返回 None
    """
    video_path = Path(video_path)
    if not video_path.exists():
        return None
    
    try:
        # 使用 ffprobe 获取视频时长
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        duration = float(data.get("format", {}).get("duration", 0))
        return duration
    except (subprocess.CalledProcessError, json.JSONDecodeError, ValueError, KeyError) as e:
        print(f"获取视频时长失败: {e}")
        return None


class VideoCopyPipeline:
    """视频复制流水线，串联视频理解和视频生成"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        output_dir: str = "output",
    ):
        """
        初始化视频复制流水线
        
        Args:
            api_key: API密钥，如果为 None 则从环境变量 ARK_API_KEY 读取
            output_dir: 输出目录，默认 "output"
        """
        load_dotenv()
        self.api_key = api_key or os.getenv("ARK_API_KEY")
        if not self.api_key:
            raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置或传入 api_key 参数")
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化各个组件
        self.video_prompt_generator = VideoPromptGenerator(api_key=self.api_key)
        self.image_prompt_generator = ImagePromptGenerator(api_key=self.api_key)
        self.video_generator = VideoGenerator(api_key=self.api_key)
        self.image_generator = ImageGenerator(api_key=self.api_key)
        self.video_splitter = VideoSplitter(
            video_output_dir=str(self.output_dir / "video"),
            audio_output_dir=str(self.output_dir / "audio"),
        )
        self.asr = ASR(
            model_size="base",
            output_dir=str(self.output_dir / "transcription"),
        )
        self.chat_prompt = ChatPrompt(api_key=self.api_key)
    
    def process(
        self,
        video_path: str,
        additional_requirements: Optional[str] = None,
        video_fps: float = 0.3,
        generate_audio: bool = True,
        save_intermediate: bool = True,
    ) -> dict:
        """
        处理视频：理解视频并生成新视频
        
        流程：
        1. 对原视频进行音视频分割
        2. 对音频部分进行语音识别
        3. 生成视频提示词
        4. 将视频提示词和音频内容通过ChatPrompt重新生成带有音频描述的提示词
        5. 提取视频的首帧图片
        6. 根据首帧图片获得图片提示词
        7. 根据图片提示词生成新的首帧图片
        8. 根据新首帧图片和增强后的视频提示词生成视频
        
        Args:
            video_path: 输入视频文件路径
            additional_requirements: 额外的需求描述，如视频长度、风格等
            video_fps: 视频采样帧率，默认 0.3
            generate_audio: 是否生成音频，默认 True
            save_intermediate: 是否保存中间文件（首帧图片、提示词等），默认 True
            
        Returns:
            包含处理结果的字典:
            {
                'split_video_path': 分离后的视频路径,
                'split_audio_path': 分离后的音频路径,
                'audio_transcription': 音频转录文本,
                'original_video_prompt': 原始视频提示词,
                'enhanced_video_prompt': 增强后的视频提示词（包含音频描述）,
                'original_first_frame_path': 原始首帧图片路径,
                'image_prompt': 图片提示词,
                'generated_first_frame_path': 生成的首帧图片路径,
                'generated_first_frame_url': 生成的首帧图片URL,
                'generated_video_path': 生成的视频路径,
                'success': 是否成功
            }
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        print("="*60)
        print("开始视频复制流程")
        print("="*60)
        
        result = {
            'split_video_path': None,
            'split_audio_path': None,
            'audio_transcription': None,
            'original_video_prompt': None,
            'enhanced_video_prompt': None,
            'original_first_frame_path': None,
            'image_prompt': None,
            'generated_first_frame_path': None,
            'generated_first_frame_url': None,
            'generated_video_path': None,
            'success': False,
        }
        
        try:
            # 步骤1: 对原视频进行音视频分割
            print("\n[步骤 1/8] 对原视频进行音视频分割")
            print("-" * 60)
            split_result = self.video_splitter.split(video_path)
            
            if not split_result.get('success'):
                raise ValueError("音视频分割失败")
            
            split_video_path = split_result.get('video')
            split_audio_path = split_result.get('audio')
            
            if not split_video_path or not split_audio_path:
                raise ValueError("音视频分割失败：未获取到分离后的文件路径")
            
            result['split_video_path'] = str(split_video_path)
            result['split_audio_path'] = str(split_audio_path)
            print(f"✓ 视频已分离: {split_video_path}")
            print(f"✓ 音频已分离: {split_audio_path}")
            
            # 步骤2: 对音频部分进行语音识别
            print("\n[步骤 2/8] 对音频部分进行语音识别")
            print("-" * 60)
            asr_result = self.asr.transcribe(
                audio_path=split_audio_path,
                save_text=save_intermediate,
                save_srt=save_intermediate,
            )
            
            audio_transcription = asr_result.get('text', '')
            result['audio_transcription'] = audio_transcription
            print(f"✓ 音频转录完成:")
            print(f"  {audio_transcription[:200]}..." if len(audio_transcription) > 200 else f"  {audio_transcription}")
            
            # 步骤3: 生成视频提示词
            print("\n[步骤 3/8] 生成视频提示词")
            print("-" * 60)
            original_video_prompt = self.video_prompt_generator.generate_prompt(
                video_path=str(video_path),
                additional_requirements=additional_requirements,
                video_fps=video_fps,
                save_file=save_intermediate,
            )
            
            result['original_video_prompt'] = original_video_prompt
            print(f"✓ 视频提示词已生成:")
            print(f"  {original_video_prompt[:200]}..." if len(original_video_prompt) > 200 else f"  {original_video_prompt}")
            
            # 步骤4: 将视频提示词和音频内容通过ChatPrompt重新生成带有音频描述的提示词
            print("\n[步骤 4/8] 通过ChatPrompt生成带有音频描述的提示词")
            print("-" * 60)
            chat_message = f"""{prompt_template}

**输入视频提示词：**
{original_video_prompt}

**输入人物对话：**
{audio_transcription if audio_transcription else "（无音频内容）"}"""
            
            enhanced_video_prompt = self.chat_prompt.chat(message=chat_message)
            result['enhanced_video_prompt'] = enhanced_video_prompt.strip()
            print(f"✓ 增强后的视频提示词已生成:")
            print(f"  {enhanced_video_prompt[:200]}..." if len(enhanced_video_prompt) > 200 else f"  {enhanced_video_prompt}")
            
            # 获取原视频时长，计算 min(原视频时长, 12)
            original_duration = get_video_duration(video_path)
            if original_duration is not None:
                duration = min(original_duration, 12)
                print(f"  原视频时长: {original_duration:.2f}秒，使用时长: {duration:.2f}秒")
            else:
                duration = 12
                print(f"  无法获取原视频时长，使用默认时长: {duration}秒")
            
            # 在提示词后追加参数
            enhanced_video_prompt = f"{enhanced_video_prompt.strip()} --ratio adaptive --dur {int(duration)}"
            result['enhanced_video_prompt'] = enhanced_video_prompt
            
            # 步骤5: 从视频中提取首帧图片
            print("\n[步骤 5/8] 提取首帧图片")
            print("-" * 60)
            original_first_frame_path = self.video_splitter.extract_first_frame(
                video_path=video_path,
                output_dir=self.output_dir / "frames" if save_intermediate else None,
            )
            
            if not original_first_frame_path:
                raise ValueError("提取首帧图片失败")
            
            result['original_first_frame_path'] = str(original_first_frame_path)
            print(f"✓ 首帧图片已提取: {original_first_frame_path}")
            
            # 步骤6: 根据首帧图片获得图片提示词
            print("\n[步骤 6/8] 根据首帧图片生成图片提示词")
            print("-" * 60)
            image_prompt = self.image_prompt_generator.generate_prompt(
                image_path=str(original_first_frame_path),
                save_file=save_intermediate,
            )
            
            result['image_prompt'] = image_prompt
            print(f"✓ 图片提示词已生成:")
            print(f"  {image_prompt[:200]}..." if len(image_prompt) > 200 else f"  {image_prompt}")
            
            # 步骤7: 根据图片提示词生成新的首帧图片
            print("\n[步骤 7/8] 根据图片提示词生成新首帧图片")
            print("-" * 60)
            image_result = self.image_generator.generate_image(
                prompt=image_prompt,
                save_file=True,
                filename=f"{video_path.stem}_generated_first_frame",
            )
            
            if not image_result.get('url'):
                raise ValueError("生成新首帧图片失败：未获取到图片URL")
            
            # 获取生成的图片URL和保存路径
            generated_first_frame_url = image_result['url']
            generated_first_frame_path = image_result.get('saved_path')
            
            if generated_first_frame_path:
                result['generated_first_frame_path'] = str(generated_first_frame_path)
                print(f"✓ 新首帧图片已生成: {generated_first_frame_path}")
            else:
                print(f"✓ 新首帧图片已生成（URL: {generated_first_frame_url[:80]}...）")
            
            result['generated_first_frame_url'] = generated_first_frame_url
            
            # 步骤8: 根据新首帧图片和增强后的视频提示词生成视频
            print("\n[步骤 8/8] 根据新首帧图片和增强后的视频提示词生成视频")
            print("-" * 60)
            generation_result = self.video_generator.generate_video(
                prompt=enhanced_video_prompt,
                first_frame_url=generated_first_frame_url,
                generate_audio=generate_audio,
                save_file=True,
            )
            
            # 从生成结果中提取视频路径
            # 注意：_save_video 方法会保存视频，我们需要获取保存的路径
            # 由于 _save_video 是私有方法，我们通过检查输出目录来找到最新生成的文件
            if hasattr(generation_result, 'id'):
                # 查找最新生成的视频文件
                video_files = sorted(
                    (self.output_dir / "video").glob("*.mp4"),
                    key=lambda x: x.stat().st_mtime,
                    reverse=True
                )
                if video_files:
                    result['generated_video_path'] = str(video_files[0])
                    print(f"✓ 新视频已生成: {video_files[0]}")
            
            result['success'] = True
            print("\n" + "="*60)
            print("视频复制流程完成！")
            print("="*60)
            
            return result
            
        except Exception as e:
            print(f"\n❌ 错误: {e}")
            result['success'] = False
            raise


def main():
    """主函数"""
    load_dotenv()
    
    # 配置
    video_path = "2.mp4"  # 输入视频文件路径
    # additional_requirements = "视频时长约5秒，风格自然流畅，镜头缓慢移动"
    
    try:
        # 创建流水线
        pipeline = VideoCopyPipeline()
        
        # 处理视频
        result = pipeline.process(
            video_path=video_path,
            # additional_requirements=additional_requirements,
            video_fps=0.3,
            generate_audio=True,
            save_intermediate=True,
        )
        
        # 输出结果
        print("\n处理结果:")
        print(f"  分离后的视频: {result['split_video_path']}")
        print(f"  分离后的音频: {result['split_audio_path']}")
        print(f"  音频转录: {result['audio_transcription'][:100]}..." if result['audio_transcription'] and len(result['audio_transcription']) > 100 else f"  音频转录: {result['audio_transcription']}")
        print(f"  原始视频提示词: {result['original_video_prompt'][:100]}..." if result['original_video_prompt'] and len(result['original_video_prompt']) > 100 else f"  原始视频提示词: {result['original_video_prompt']}")
        print(f"  增强后的视频提示词: {result['enhanced_video_prompt'][:100]}..." if result['enhanced_video_prompt'] and len(result['enhanced_video_prompt']) > 100 else f"  增强后的视频提示词: {result['enhanced_video_prompt']}")
        print(f"  原始首帧图片: {result['original_first_frame_path']}")
        print(f"  图片提示词: {result['image_prompt'][:100]}..." if result['image_prompt'] and len(result['image_prompt']) > 100 else f"  图片提示词: {result['image_prompt']}")
        print(f"  生成的首帧图片: {result['generated_first_frame_path']}")
        print(f"  生成的首帧URL: {result['generated_first_frame_url']}")
        print(f"  生成视频: {result['generated_video_path']}")
        print(f"  成功: {result['success']}")
        
        return result
        
    except Exception as e:
        print(f"错误: {e}")
        raise


if __name__ == "__main__":
    main()

