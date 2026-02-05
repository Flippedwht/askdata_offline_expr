'''
Author: wangpengyao wangpengyao@cnic.cn
Date: 2025-02-27 16:18:11
LastEditors: wangpengyao wangpengyao@cnic.cn
LastEditTime: 2025-02-27 21:02:34
FilePath: /sciencedb-fastapi/fastapi-sdb-rag/utils/http.py
Description: 文件描述
'''

import orjson
from pydantic import BaseModel
from typing import Any
import base64

def success(data):
  return {
    "code": 20000,
    "data": data,
  }

def error(msg,msgEn=""):
  if msgEn == "":
    msgEn = msg
  return {
    "code": 50000,
    "data": None,
    "msg": msg,
    "msgEn": msgEn
  }


def image_to_base64(path: str) -> str:
  with open(path, "rb") as image_file:
      encoded = base64.b64encode(image_file.read()).decode("utf-8")
      return encoded
  
class SSEEventMessage(BaseModel):
  message: Any

class SSEEvent(BaseModel):
  id: str
  event: str # We actually have an enum here, but I will use str
  data: SSEEventMessage
  def serialize(self):
    eventId_str = f"id: {self.id}"
    event_str = f"event: {self.event}"
    msg_str = orjson.dumps(self.data.model_dump(mode='json')).decode()
    data_str = f"data: {msg_str}"
    return f"{eventId_str}\n{event_str}\n{data_str}\n\n"
  
  @classmethod
  def from_dict(cls, data: dict) -> "SSEEvent":
    """
    从字典创建SSEEvent对象
    
    Args:
        data: 包含id、event、data字段的字典
        
    Returns:
        SSEEvent: 创建的SSE事件对象
        
    Raises:
        ValueError: 当字典格式不正确时
    """
    if not isinstance(data, dict):
      raise ValueError("Input must be a dictionary")
    
    required_fields = ['id', 'event', 'data']
    for field in required_fields:
      if field not in data:
        raise ValueError(f"Missing required field: {field}")
    
    # 确保data字段是SSEEventMessage对象
    if isinstance(data['data'], dict):
      data['data'] = SSEEventMessage(**data['data'])
    elif not isinstance(data['data'], SSEEventMessage):
      raise ValueError("data field must be a dictionary or SSEEventMessage object")
    
    return cls(**data)
  
  @classmethod
  def deserialize(cls, sse_string: str) -> "SSEEvent":
    """
    反序列化SSE事件字符串为SSEEvent对象
    
    Args:
        sse_string: SSE事件字符串
        
    Returns:
        SSEEvent: 反序列化后的SSE事件对象
        
    Raises:
        ValueError: 当SSE字符串格式不正确时
    """
    lines = sse_string.strip().split('\n')
    event_data = {}
    
    for line in lines:
      if line.startswith('id: '):
        event_data['id'] = line[4:]
      elif line.startswith('event: '):
        event_data['event'] = line[7:]
      elif line.startswith('data: '):
        data_str = line[6:]
        try:
          data_dict = orjson.loads(data_str)
          event_data['data'] = SSEEventMessage(**data_dict)
        except Exception as e:
          raise ValueError(f"Failed to parse data field: {e}")
    
    if 'id' not in event_data or 'event' not in event_data or 'data' not in event_data:
      raise ValueError("Missing required fields in SSE event string")
    
    return cls(**event_data)  