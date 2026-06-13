import logging
import os


import os
from dotenv import load_dotenv
from typing import Literal,Optional,Any
from pydantic import BaseModel,Field

from utils.config_loader import load_config
from langchain_openrouter import ChatOpenRouter

from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()

class ConfigLoader:
    def __init__(self):
        print(f" loaded config...")
        self.config=load_config()
    def __getitem__(self,key):
        return self.config[key]
    
class ModelLoader(BaseModel):
    model_provider:Literal['nvidia','gemini','openrouter_liquidai']="gemini"
    config:Optional[ConfigLoader]=Field(default=None,exclude=True)

    def model_post_init(self, context:Any)->None:
        self.config=ConfigLoader()

    class Config:
        arbitrary_types_allowed = True
    def load_llm(self):
        print("llm is loading..")
        print(f"loading model from provider:{self.model_provider}")
        if self.model_provider=="gemini":
            print("loading gemini llm ")
            google_api_key=os.getenv("GOOGLE_API_KEY")

            model_name=self.config['llm']['gemini']['model_name']
            llm=ChatGoogleGenerativeAI(model=model_name,api_key=google_api_key)
        elif self.model_provider=="nvidia":
            print("loading nvidia llm ")
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY")

            model_name=self.config['llm']['nvidia']['model_name']
            llm = ChatOpenRouter(
                model=model_name,
                api_key=openrouter_api_key,
                # temperature=0.8,
            )
        elif self.model_provider=="openrouter_liquidai":
            print("loading openrouter liquidai model ")
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY")

            model_name=self.config['llm']['openrouter_liquidai']['model_name']
            llm = ChatOpenRouter(
                model=model_name,
                api_key=openrouter_api_key,
                # temperature=0.8,
            )
        return llm
    

if __name__=="__main__":
    obj=ModelLoader()

    print("llm ", obj.load_llm())