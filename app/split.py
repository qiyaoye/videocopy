import subprocess
from pathlib import Path
from typing import Optional, Union


class VideoSplitter:
    """视频分离器类，使用 ffmpeg 将视频分离成视频和音频"""

    def __init__(
        self,
        video_output_dir: str = "output/video",
        audio_output_dir: str = "output/audio",
    ):
        """
        初始化视频分离器
        
        Args:
            video_output_dir: 分离后的视频文件输出目录
            audio_output_dir: 分离后的音频文件输出目录
        """
        self.video_output_dir = Path(video_output_dir)
        self.audio_output_dir = Path(audio_output_dir)
        self.video_output_dir.mkdir(parents=True, exist_ok=True)
        self.audio_output_dir.mkdir(parents=True, exist_ok=True)

    def _get_audio_codec(self, audio_codec: str, audio_ext: str) -> str:
        """
        根据输出格式自动选择合适的音频编码器
        
        Args:
            audio_codec: 用户指定的编码器
            audio_ext: 输出文件扩展名
        
        Returns:
            合适的音频编码器
        """
        # 如果用户指定了非 copy 的编码器，直接使用
        if audio_codec != "copy":
            return audio_codec
        
        # 根据输出格式自动选择编码器
        audio_ext_lower = audio_ext.lower()
        if audio_ext_lower == "mp3":
            return "libmp3lame"
        elif audio_ext_lower in ["m4a", "aac"]:
            return "copy"  # AAC 格式可以使用 copy
        elif audio_ext_lower == "wav":
            return "pcm_s16le"  # WAV 格式使用 PCM
        elif audio_ext_lower == "flac":
            return "flac"
        elif audio_ext_lower == "opus":
            return "libopus"
        else:
            # 默认尝试 copy，如果失败用户需要手动指定编码器
            return "copy"

    def split(
        self,
        video_path: Union[str, Path],
        video_codec: str = "copy",
        audio_codec: str = "copy",
        video_ext: str = "mp4",
        audio_ext: str = "mp3",
    ) -> dict:
        """
        将视频文件分离成视频和音频
        
        Args:
            video_path: 输入视频文件路径
            video_codec: 视频编码格式，默认 'copy'（直接复制，不重新编码）
            audio_codec: 音频编码格式，默认 'copy'（会自动根据输出格式选择）
                        如果需要转换格式，可以使用 'libmp3lame'（mp3）、'aac'（aac）等
            video_ext: 输出视频文件扩展名，默认 'mp4'
            audio_ext: 输出音频文件扩展名，默认 'mp3'
        
        Returns:
            包含分离后文件路径的字典:
            {
                'video': 视频文件路径,
                'audio': 音频文件路径,
                'success': 是否成功
            }
        
        Raises:
            FileNotFoundError: 当视频文件不存在时
            subprocess.CalledProcessError: 当 ffmpeg 执行失败时
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        # 生成输出文件名
        video_stem = video_path.stem
        video_output = self.video_output_dir / f"{video_stem}_video.{video_ext}"
        audio_output = self.audio_output_dir / f"{video_stem}_audio.{audio_ext}"

        # 自动选择合适的音频编码器
        actual_audio_codec = self._get_audio_codec(audio_codec, audio_ext)
        if actual_audio_codec != audio_codec:
            print(f"注意: 输出格式为 {audio_ext}，自动使用编码器: {actual_audio_codec}")

        print(f"----- 开始分离视频: {video_path} -----")
        print(f"视频输出: {video_output}")
        print(f"音频输出: {audio_output}")

        result = {"video": None, "audio": None, "success": False}

        try:
            # 分离视频（无音频）
            print("----- 提取视频流（无音频）-----")
            video_cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-c:v", video_codec,
                "-an",  # 不包含音频
                "-y",   # 覆盖输出文件
                str(video_output),
            ]
            subprocess.run(
                video_cmd,
                check=True,
                capture_output=True,
                text=True,
            )
            result["video"] = video_output
            print(f"----- 视频已保存到: {video_output} -----")

            # 分离音频
            print("----- 提取音频流 -----")
            audio_cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-vn",  # 不包含视频
                "-c:a", actual_audio_codec,
                "-y",   # 覆盖输出文件
                str(audio_output),
            ]
            subprocess.run(
                audio_cmd,
                check=True,
                capture_output=True,
                text=True,
            )
            result["audio"] = audio_output
            print(f"----- 音频已保存到: {audio_output} -----")

            result["success"] = True
            print("----- 视频分离完成 -----")
            return result

        except subprocess.CalledProcessError as e:
            print(f"----- ffmpeg 执行失败 -----")
            print(f"错误信息: {e.stderr if e.stderr else e.stdout}")
            raise
        except FileNotFoundError:
            print("----- 错误: 未找到 ffmpeg，请确保已安装 ffmpeg 并添加到系统 PATH -----")
            raise

    def extract_video_only(
        self,
        video_path: Union[str, Path],
        video_codec: str = "copy",
        video_ext: str = "mp4",
    ) -> Optional[Path]:
        """
        仅提取视频（无音频）
        
        Args:
            video_path: 输入视频文件路径
            video_codec: 视频编码格式，默认 'copy'
            video_ext: 输出视频文件扩展名，默认 'mp4'
        
        Returns:
            输出视频文件路径，失败返回 None
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        video_stem = video_path.stem
        video_output = self.video_output_dir / f"{video_stem}_video.{video_ext}"

        print(f"----- 提取视频（无音频）: {video_path} -----")
        try:
            cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-c:v", video_codec,
                "-an",
                "-y",
                str(video_output),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"----- 视频已保存到: {video_output} -----")
            return video_output
        except subprocess.CalledProcessError as e:
            print(f"提取视频失败: {e.stderr if e.stderr else e.stdout}")
            return None

    def extract_audio_only(
        self,
        video_path: Union[str, Path],
        audio_codec: str = "copy",
        audio_ext: str = "mp3",
    ) -> Optional[Path]:
        """
        仅提取音频
        
        Args:
            video_path: 输入视频文件路径
            audio_codec: 音频编码格式，默认 'copy'（会自动根据输出格式选择）
                        如果需要转换格式，可以使用 'libmp3lame'（mp3）、'aac'（aac）等
            audio_ext: 输出音频文件扩展名，默认 'mp3'
        
        Returns:
            输出音频文件路径，失败返回 None
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        video_stem = video_path.stem
        audio_output = self.audio_output_dir / f"{video_stem}_audio.{audio_ext}"

        # 自动选择合适的音频编码器
        actual_audio_codec = self._get_audio_codec(audio_codec, audio_ext)
        if actual_audio_codec != audio_codec:
            print(f"注意: 输出格式为 {audio_ext}，自动使用编码器: {actual_audio_codec}")

        print(f"----- 提取音频: {video_path} -----")
        try:
            cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-vn",
                "-c:a", actual_audio_codec,
                "-y",
                str(audio_output),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"----- 音频已保存到: {audio_output} -----")
            return audio_output
        except subprocess.CalledProcessError as e:
            print(f"提取音频失败: {e.stderr if e.stderr else e.stdout}")
            return None

    def extract_first_frame(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        image_format: str = "png",
    ) -> Optional[Path]:
        """
        从视频中提取首帧图片
        
        Args:
            video_path: 输入视频文件路径
            output_dir: 输出目录，如果为 None 则使用 video_output_dir
            image_format: 输出图片格式，默认 'png'（支持 png, jpg, jpeg）
        
        Returns:
            输出图片文件路径，失败返回 None
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        if output_dir is None:
            output_dir = self.video_output_dir
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        video_stem = video_path.stem
        image_output = output_dir / f"{video_stem}_first_frame.{image_format}"

        print(f"----- 提取首帧图片: {video_path} -----")
        try:
            cmd = [
                "ffmpeg",
                "-i", str(video_path),
                "-vf", "select=eq(n\\,0)",  # 选择第一帧
                "-frames:v", "1",  # 只输出一帧
                "-y",
                str(image_output),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"----- 首帧图片已保存到: {image_output} -----")
            return image_output
        except subprocess.CalledProcessError as e:
            print(f"提取首帧图片失败: {e.stderr if e.stderr else e.stdout}")
            return None


if __name__ == "__main__":
    # 示例用法
    video_file = "1.mp4"  # 替换为实际的视频文件路径

    try:
        splitter = VideoSplitter()
        
        # 方法1: 同时分离视频和音频
        result = splitter.split(video_file)
        print(f"\n分离结果:")
        print(f"视频文件: {result['video']}")
        print(f"音频文件: {result['audio']}")
        print(f"成功: {result['success']}")
        
        # 方法2: 仅提取视频（无音频）
        # video_path = splitter.extract_video_only(video_file)
        # print(f"视频文件: {video_path}")
        
        # 方法3: 仅提取音频
        # audio_path = splitter.extract_audio_only(video_file, audio_codec="libmp3lame")
        # print(f"音频文件: {audio_path}")
        
    except Exception as e:
        print(f"错误: {e}")

