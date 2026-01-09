import os
from pathlib import Path
from typing import Optional, Union
import torch
import whisper


def _format_timestamp(seconds: float) -> str:
    """
    将秒数转换为 SRT 格式的时间戳 (HH:MM:SS,mmm)
    
    Args:
        seconds: 秒数（可以是小数）
    
    Returns:
        SRT 格式的时间戳字符串，例如 "00:01:23,456"
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


class ASR:
    """语音识别类，使用 Google Whisper 进行语音转文字，优化 PyTorch GPU 加速"""

    def __init__(
        self,
        model_size: str = "base",
        output_dir: str = "output/transcription",
        device: Optional[str] = None,
        compute_type: str = "float16",
    ):
        """
        初始化语音识别器
        
        Args:
            model_size: Whisper 模型大小，可选值: tiny, base, small, medium, large
                       默认使用 base，平衡速度和准确度
            output_dir: 转录文本输出目录
            device: 指定设备，'cuda' 或 'cpu'，如果为 None 则自动检测
            compute_type: 计算类型，'float16'（更快，GPU推荐）、'float32'（更准确）、'int8'（最快但精度较低）
        """
        self.model_size = model_size
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 自动检测设备
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
                print(f"----- 检测到 CUDA 设备: {torch.cuda.get_device_name(0)} -----")
            else:
                self.device = "cpu"
                print("----- 使用 CPU 模式 -----")
        else:
            self.device = device
            if device == "cuda" and not torch.cuda.is_available():
                print("警告: 请求使用 CUDA 但未检测到 GPU，将使用 CPU")
                self.device = "cpu"
        
        self.compute_type = compute_type
        
        print(f"----- 加载 Whisper 模型: {model_size} (设备: {self.device}) -----")
        # 显式指定设备加载模型
        self.model = whisper.load_model(model_size, device=self.device)
        
        # 如果使用 GPU 且启用 float16，提示将在转录时使用
        if self.device == "cuda" and compute_type == "float16":
            print("----- 将在转录时使用 float16 精度加速 -----")
        
        print("----- 模型加载完成 -----")

    def transcribe(
        self,
        audio_path: Union[str, Path],
        language: Optional[str] = None,
        task: str = "transcribe",
        save_text: bool = True,
        save_srt: bool = True,
        fp16: Optional[bool] = None,
        beam_size: int = 5,
        best_of: int = 5,
        temperature: float = 0.0,
        compression_ratio_threshold: float = 2.4,
        logprob_threshold: float = -1.0,
        no_speech_threshold: float = 0.6,
        condition_on_previous_text: bool = True,
        initial_prompt: Optional[str] = None,
        word_timestamps: bool = False,
        prepend_punctuations: Optional[str] = None,
        append_punctuations: Optional[str] = None,
    ) -> dict:
        """
        将音频文件转换为文字（优化 GPU 加速）
        
        Args:
            audio_path: 音频文件路径（支持 mp3, wav, m4a, flac 等格式）
            language: 音频语言代码（如 'zh', 'en'），如果为 None 则自动检测
            task: 任务类型，'transcribe'（转录）或 'translate'（翻译为英文），默认 'transcribe'
            save_text: 是否保存转录文本到文件，默认 True
            save_srt: 是否保存 SRT 字幕文件，默认 True
            fp16: 是否使用半精度浮点数，如果为 None 则根据设备自动选择（GPU 默认 True）
            beam_size: Beam search 大小，越大越准确但越慢，默认 5
            best_of: 候选数量，默认 5
            temperature: 采样温度，0.0 表示贪婪解码（最快），默认 0.0
            compression_ratio_threshold: 压缩比阈值，用于检测无意义输出，默认 2.4
            logprob_threshold: 对数概率阈值，默认 -1.0
            no_speech_threshold: 无语音阈值，默认 0.6
            condition_on_previous_text: 是否基于前文条件，默认 True
            initial_prompt: 初始提示文本，可以帮助提高准确度
            word_timestamps: 是否包含词级时间戳，默认 False（保存 SRT 时会自动启用分段时间戳）
            prepend_punctuations: 前置标点符号
            append_punctuations: 后置标点符号
        
        Returns:
            包含转录结果的字典，包含以下字段:
            - text: 转录的文本
            - language: 检测到的语言
            - segments: 分段信息列表
            - 其他 Whisper 返回的字段
        
        Raises:
            FileNotFoundError: 当音频文件不存在时
            ValueError: 当任务类型无效时
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        
        if task not in ["transcribe", "translate"]:
            raise ValueError(f"无效的任务类型: {task}，必须是 'transcribe' 或 'translate'")
        
        # 自动设置 fp16（GPU 默认启用）
        if fp16 is None:
            fp16 = self.device == "cuda" and self.compute_type == "float16"
        
        print(f"----- 开始转录音频: {audio_path} -----")
        print(f"任务类型: {task}, 语言: {language or '自动检测'}, 设备: {self.device}, fp16: {fp16}")
        
        # 使用优化的参数执行转录
        with torch.inference_mode():  # 禁用梯度计算，节省内存和加速
            transcribe_kwargs = {
                "language": language,
                "task": task,
                "fp16": fp16,
                "beam_size": beam_size,
                "best_of": best_of,
                "temperature": temperature,
                "compression_ratio_threshold": compression_ratio_threshold,
                "logprob_threshold": logprob_threshold,
                "no_speech_threshold": no_speech_threshold,
                "condition_on_previous_text": condition_on_previous_text,
                "word_timestamps": word_timestamps,
            }
            
            # 只在提供时才添加可选参数
            if initial_prompt is not None:
                transcribe_kwargs["initial_prompt"] = initial_prompt
            if prepend_punctuations is not None:
                transcribe_kwargs["prepend_punctuations"] = prepend_punctuations
            if append_punctuations is not None:
                transcribe_kwargs["append_punctuations"] = append_punctuations
            
            result = self.model.transcribe(str(audio_path), **transcribe_kwargs)
        
        print(f"----- 转录完成 -----")
        print(f"检测到的语言: {result.get('language', '未知')}")
        print(f"转录文本: {result['text'][:100]}..." if len(result['text']) > 100 else f"转录文本: {result['text']}")
        
        # 保存文本文件
        if save_text:
            self._save_text(result, audio_path)
        
        # 保存 SRT 字幕文件
        if save_srt:
            self._save_srt(result, audio_path)
        
        return result

    def _save_text(self, result: dict, audio_path: Path) -> Optional[Path]:
        """
        将转录结果保存为文本文件
        
        Args:
            result: Whisper 返回的转录结果
            audio_path: 原始音频文件路径
        
        Returns:
            保存的文本文件路径，如果保存失败则返回 None
        """
        try:
            # 生成输出文件名（使用音频文件名）
            audio_stem = audio_path.stem
            text_filename = f"{audio_stem}_transcription.txt"
            text_path = self.output_dir / text_filename
            
            # 保存完整结果（包含分段信息）
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(f"语言: {result.get('language', '未知')}\n")
                f.write(f"任务类型: {result.get('task', 'transcribe')}\n")
                f.write("\n" + "="*50 + "\n")
                f.write("转录文本:\n")
                f.write("="*50 + "\n")
                f.write(result['text'])
                f.write("\n\n" + "="*50 + "\n")
                f.write("分段信息:\n")
                f.write("="*50 + "\n")
                
                for segment in result.get('segments', []):
                    f.write(f"\n[{segment['start']:.2f}s - {segment['end']:.2f}s]\n")
                    f.write(f"{segment['text']}\n")
            
            print(f"----- 转录文本已保存到: {text_path} -----")
            return text_path
        except Exception as e:
            print(f"保存转录文本失败: {e}")
            return None

    def _save_srt(self, result: dict, audio_path: Path) -> Optional[Path]:
        """
        将转录结果保存为 SRT 字幕文件
        
        Args:
            result: Whisper 返回的转录结果
            audio_path: 原始音频文件路径
        
        Returns:
            保存的 SRT 文件路径，如果保存失败则返回 None
        """
        try:
            segments = result.get('segments', [])
            if not segments:
                print("警告: 没有找到分段信息，无法生成 SRT 文件")
                return None
            
            # 生成输出文件名（使用音频文件名）
            audio_stem = audio_path.stem
            srt_filename = f"{audio_stem}_subtitle.srt"
            srt_path = self.output_dir / srt_filename
            
            # 生成 SRT 格式内容
            with open(srt_path, "w", encoding="utf-8") as f:
                for index, segment in enumerate(segments, start=1):
                    # SRT 格式：
                    # 序号
                    # 开始时间 --> 结束时间
                    # 字幕文本
                    # 空行
                    start_time = _format_timestamp(segment['start'])
                    end_time = _format_timestamp(segment['end'])
                    text = segment['text'].strip()
                    
                    f.write(f"{index}\n")
                    f.write(f"{start_time} --> {end_time}\n")
                    f.write(f"{text}\n")
                    f.write("\n")
            
            print(f"----- SRT 字幕文件已保存到: {srt_path} -----")
            return srt_path
        except Exception as e:
            print(f"保存 SRT 字幕文件失败: {e}")
            return None

    def transcribe_video(
        self,
        video_path: Union[str, Path],
        language: Optional[str] = None,
        task: str = "transcribe",
        save_text: bool = True,
        save_srt: bool = True,
    ) -> dict:
        """
        从视频文件中提取音频并转录
        
        Args:
            video_path: 视频文件路径（支持 mp4, avi, mov 等格式）
            language: 音频语言代码（如 'zh', 'en'），如果为 None 则自动检测
            task: 任务类型，'transcribe'（转录）或 'translate'（翻译为英文），默认 'transcribe'
            save_text: 是否保存转录文本到文件，默认 True
            save_srt: 是否保存 SRT 字幕文件，默认 True
        
        Returns:
            包含转录结果的字典
        
        Note:
            Whisper 可以直接处理视频文件，会自动提取音频部分
        """
        return self.transcribe(
            video_path, 
            language=language, 
            task=task, 
            save_text=save_text,
            save_srt=save_srt
        )


if __name__ == "__main__":
    # 示例用法
    audio_file = "output/audio/1_audio.mp3"  # 替换为实际的音频文件路径
    
    try:
        # 自动检测并使用 GPU（如果可用）
        asr = ASR(model_size="base", compute_type="float16")
        
        # 使用优化的参数进行转录
        result = asr.transcribe(
            audio_file,
            language=None,  # 自动检测语言
            task="transcribe",
            save_text=False,  # 保存文本文件
            save_srt=True,  # 保存 SRT 字幕文件
            fp16=True,  # GPU 加速
            beam_size=5,  # 平衡速度和准确度
            temperature=0.0,  # 贪婪解码，最快
        )
        print(f"\n完整转录结果:\n{result['text']}")
    except Exception as e:
        print(f"错误: {e}")

