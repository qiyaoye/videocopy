import os
from typing import Optional, Dict, Any
from volcenginesdkarkruntime import Ark
from dotenv import load_dotenv


class ChatPrompt:
    """单次对话类，用于与火山方舟大模型进行单次对话交互"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://ark.cn-beijing.volces.com/api/v3",
        model: str = "doubao-seed-1-6-251015",
    ):
        """
        初始化对话客户端
        
        Args:
            api_key: API密钥，如果为 None 则从环境变量 ARK_API_KEY 读取（支持 .env 文件）
            base_url: API基础URL，默认 "https://ark.cn-beijing.volces.com/api/v3"
            model: 使用的模型ID，默认 "doubao-seed-1-6-251015"
            
        Raises:
            ValueError: 当 API 密钥未设置时
        """
        load_dotenv()
        self.api_key = api_key or os.getenv('ARK_API_KEY')
        if not self.api_key:
            raise ValueError("ARK_API_KEY 未设置，请在 .env 文件中设置或传入 api_key 参数")
        
        self.base_url = base_url
        self.model = model
        self.client = Ark(
            base_url=self.base_url,
            api_key=self.api_key,
        )
    
    def chat(
        self,
        message: str,
        model: Optional[str] = None,
        thinking: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        发送单条消息并获取回复
        
        Args:
            message: 用户消息内容
            model: 使用的模型ID，如果为 None 则使用初始化时的模型
            thinking: 思考模式配置，例如 {"type": "disabled"} 来禁用深度思考
            
        Returns:
            模型返回的回复内容
        """
        # 使用传入的 model 或默认的 model
        used_model = model or self.model
        
        # 构建请求参数
        request_params: Dict[str, Any] = {
            "model": used_model,
            "messages": [{"role": "user", "content": message}],
        }
        
        # 如果提供了 thinking 参数，添加到请求中
        if thinking is not None:
            request_params["thinking"] = thinking
        
        # 调用 API
        completion = self.client.chat.completions.create(**request_params)
        
        # 返回回复内容
        return completion.choices[0].message.content


def main():
    """示例用法"""
    load_dotenv()
    
    try:
        # 创建对话实例
        chat = ChatPrompt()
        
        # 单次对话
        response = chat.chat(
            message="请将下面内容进行结构化处理：火山方舟是火山引擎推出的大模型服务平台，提供模型训练、推理、评测、精调等全方位功能与服务，并重点支撑大模型生态。 火山方舟通过稳定可靠的安全互信方案，保障模型提供方的模型安全与模型使用者的信息安全，加速大模型能力渗透到千行百业，助力模型提供方和使用者实现商业新增长。"
        )
        print(response)
        
    except Exception as e:
        print(f"错误: {e}")
        raise


if __name__ == "__main__":
    main()